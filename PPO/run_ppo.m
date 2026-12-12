% RUN_PPO  Train (if needed) and evaluate the global PPO scheduler on WRAN, one SNR after another.
%
%   SNRS="0 1 2" NWORK=4 matlab -batch "run('PPO/run_ppo.m')"
%   optional: FRAMES (default 100000), EPISODES (default 50000), EPOCHS (PPO update epochs, default 4)
%
% Same protocol as the tanh-MI run (../run_tanh_mi.m): cluster size 1, 5 sweeps, a policy trained
% per SNR at that SNR, 100k evaluation frames, plus early stopping on a zero syndrome.
% Policies: PPO/policies/ppo_wran_snr_<snr>_<episodes>ep_<epochs>epoch.mat (training resumes from a
% .ckpt.mat file). Results: PPO/results/ppo_snr_<snr>_<episodes>ep_<epochs>epoch.mat, saved after every
% 1000-frame chunk; a rerun resumes.
here = fileparts(mfilename('fullpath'));
addpath(here);
snrs = str2num(getenv('SNRS')); %#ok<ST2NM>
nwork = str2double(getenv('NWORK'));
maxNumCompThreads(nwork);                        % the job's CPUs, not every core of the node
frames = 100000;   if ~isempty(getenv('FRAMES')),   frames   = str2double(getenv('FRAMES'));   end
episodes = 50000;  if ~isempty(getenv('EPISODES')), episodes = str2double(getenv('EPISODES')); end
maxnumiter = 5;  chunk = 1000;
hp = struct('lr', 1e-3, 'gamma', 1.0, 'gae_lambda', 0.95, 'clip_eps', 0.2, 'update_epochs', 4, ...
            'minibatch_size', 512, 'rollout_steps', 8192, 'ent_coef', 0.003, 'vf_coef', 0.5, ...
            'max_grad_norm', 0.5, 'hidden', 32, 'batch_frames', 64);
if ~isempty(getenv('EPOCHS')), hp.update_epochs = str2double(getenv('EPOCHS')); end

load(fullfile(here, '..', 'Matrices', 'wran_384_256.mat'), 'P', 'BlockSize');
H = ldpcQuasiCyclicMatrix(BlockSize, P);
cfg = ldpcEncoderConfig(H);
k = cfg.NumInformationBits;  R = k / cfg.BlockLength;
for d = {'policies', 'results'}, if ~exist(fullfile(here, d{1}), 'dir'), mkdir(fullfile(here, d{1})); end, end

% Fresh seeds every session: default pool seeds are fixed, so a resumed run would replay old noise.
% The SNRs are mixed in because jobs that start in the same second get the same 'shuffle' seed.
rng('shuffle');  seed0 = mod(randi(2^31 - 1) + 1000003 * sum(snrs), 2^31 - 1);  rng(seed0);
fprintf('seed0=%d\n', seed0);

for snr = snrs
    % ---- train ----
    tag = sprintf('snr_%g_%dep_%depoch', snr, episodes, hp.update_epochs);
    pol_file = fullfile(here, 'policies', ['ppo_wran_' tag '.mat']);
    if exist(pol_file, 'file')
        load(pol_file, 'net');
        fprintf('[%s] snr=%g policy loaded: %s\n', datestr(now), snr, pol_file);
    else
        t0 = tic;
        net = train_PPO(H, snr, R, episodes, maxnumiter, hp, strrep(pol_file, '.mat', '.ckpt.mat'));
        save(pol_file, 'net', 'hp', 'episodes', 'snr', 'maxnumiter');
        fprintf('[%s] snr=%g trained in %.2fh -> %s\n', datestr(now), snr, toc(t0) / 3600, pol_file);
    end

    % ---- evaluate in chunks ----
    if nwork > 1 && isempty(gcp('nocreate'))
        c = parcluster('local');  c.JobStorageLocation = tempname;  mkdir(c.JobStorageLocation);
        parpool(c, nwork);
        spmd, rng(seed0 + spmdIndex, 'twister'); end
    end
    f = fullfile(here, 'results', ['ppo_' tag '.mat']);
    done = 0;  bit_err = 0;  frame_err = 0;  step_sum = 0;  evalTime = 0;
    if exist(f, 'file'), load(f, 'done', 'bit_err', 'frame_err', 'step_sum', 'evalTime'); end
    while done < frames
        n = min(chunk, frames - done);
        t1 = tic;
        [b, fe, st] = Sim_ppo(H, k, net, snr, R, n, maxnumiter);
        evalTime = evalTime + toc(t1);
        bit_err = bit_err + b;  frame_err = frame_err + fe;  step_sum = step_sum + st;  done = done + n;
        BER = bit_err / (done * k);  FER = frame_err / done;
        save([f '.tmp.mat'], 'done', 'bit_err', 'frame_err', 'step_sum', 'evalTime', 'BER', 'FER', 'snr', 'frames');
        movefile([f '.tmp.mat'], f);             % atomic: a kill mid-save can't corrupt the checkpoint
        rate = done / evalTime;
        fprintf('[%s] snr=%g %d/%d frames | %.2f frames/s | BER %.3e | FER %.3e | mean steps %.0f | ETA %.2fh\n', ...
            datestr(now), snr, done, frames, rate, BER, FER, step_sum / done, (frames - done) / rate / 3600);
    end
    fprintf('RESULT ppo snr=%g frames=%d BER=%g FER=%g evalTime=%.1fs\n', snr, frames, BER, FER, evalTime);
end
