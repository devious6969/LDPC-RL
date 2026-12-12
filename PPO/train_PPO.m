function net = train_PPO(H, snr_db, R, episodes, i_max, hp, ckpt_file)
% TRAIN_PPO  Train the global PPO scheduler at one Eb/N0 and return its weights (struct of doubles).
%
% Episode = one all-zero-codeword AWGN frame (the same channel as train.m), decoded for up to i_max
% sweeps; each sweep updates every check once in the order the policy samples. Reward +1 on the step
% the syndrome becomes zero (the episode ends there), else 0.
%
% Episodes are collected hp.batch_frames at a time (collect below): the frames advance one step together,
% so the policy is evaluated once per step for all of them. Each frame draws its own noise and sampling
% numbers and is stored as a whole episode, so the buffer is the same as decoding the frames one by one.
% Once the buffer holds at least hp.rollout_steps steps, the policy gets one PPO update: GAE advantages,
% hp.update_epochs passes of shuffled minibatches, global gradient-norm clipping, Adam.
%
% ckpt_file: training state is saved there at update boundaries (every 10 min) and resumed from if
% it exists, so a killed job loses at most 10 minutes of training.
core = ppo_core();
g = core.graph(H);
K = g.K;  n = g.n;  D = 8;
sigma = sqrt(1 / (2 * R * 10^(snr_db / 10)));

% ---- start or resume ----
if exist(ckpt_file, 'file')
    ck = load(ckpt_file);
    net = ck.net;  adam = ck.adam;  ep = ck.ep;  stats = ck.stats;
    rng(ck.rng_state);
    fprintf('train_PPO: resuming after episode %d (%d updates done)\n', ep, stats.updates);
else
    net = core.init_net(hp.hidden, D);
    adam = struct('avg', [], 'avg_sq', [], 'iteration', 0);
    ep = 0;
    stats = struct('success', false(1, episodes), 'steps', zeros(1, episodes), 'time', 0, 'updates', 0);
end
net_dl = structfun(@dlarray, net, 'UniformOutput', false);

% ---- rollout buffer: one entry per step, whole episodes in order ----
cap = hp.rollout_steps + hp.batch_frames * K * i_max;
buf.X = zeros(K, D, cap, 'single');  buf.mask = false(K, cap);  buf.a = zeros(1, cap);
buf.logp = zeros(1, cap);  buf.r = zeros(1, cap);  buf.done = false(1, cap);
N = 0;
t0 = tic;  last_save = tic;  ep_start = ep;

while ep < episodes
    B = min(hp.batch_frames, episodes - ep);
    L0 = zeros(B, n);  U = zeros(B, K * i_max);            % frame b = row b
    for b = 1:B                                            % drawn frame by frame: independent of batch_frames
        L0(b, :) = 2 * (1 + sigma * randn(1, n)) / sigma^2;
        U(b, :) = rand(1, K * i_max);                      % frame b's sampling numbers, one per step
    end
    episode = collect(core, g, net, L0, U, i_max);
    for b = 1:B                                            % append whole episodes, frame by frame
        T = numel(episode(b).a);  id = N + (1:T);
        buf.X(:, :, id) = episode(b).X;  buf.mask(:, id) = episode(b).mask;
        buf.a(id) = episode(b).a;  buf.logp(id) = episode(b).logp;
        buf.r(id) = 0;  buf.r(N + T) = episode(b).decoded;
        buf.done(id) = false;  buf.done(N + T) = true;
        N = N + T;
        stats.success(ep + b) = episode(b).decoded;  stats.steps(ep + b) = T;
    end
    ep = ep + B;

    % ---- PPO update ----
    if N >= hp.rollout_steps
        [net_dl, adam] = ppo_update(core, net_dl, adam, buf, N, K, hp);
        net = structfun(@extractdata, net_dl, 'UniformOutput', false);
        N = 0;  stats.updates = stats.updates + 1;
        if toc(last_save) > 600
            save_ckpt(ckpt_file, net, adam, ep, stats, stats.time + toc(t0));
            last_save = tic;
        end
    end
    if floor(ep / 1000) > floor((ep - B) / 1000)           % crossed a multiple of 1000
        recent = max(1, ep - 999):ep;
        fprintf('[%s] episode %d/%d | decoded %.3f | mean steps %.0f | updates %d | ETA %.2fh\n', ...
            datestr(now), ep, episodes, mean(stats.success(recent)), mean(stats.steps(recent)), ...
            stats.updates, toc(t0) / (ep - ep_start) * (episodes - ep) / 3600);
    end
end
stats.time = stats.time + toc(t0);
save_ckpt(ckpt_file, net, adam, episodes, stats, stats.time);
fprintf('train_PPO: %d episodes at %g dB in %.2fh, %d updates\n', episodes, snr_db, stats.time / 3600, stats.updates);
end


function episode = collect(core, g, net, L0, U, i_max)
% Decode the B frames L0 (B x n) together, sampling each step from the policy: frame b's t-th choice is
% the first check whose cumulative probability reaches U(b, t). A frame stops on the step its syndrome
% becomes zero. episode(b): X (K x D x T single), mask (K x T), a, logp (1 x T), decoded.
[B, ~] = size(L0);  K = g.K;  T_max = K * i_max;
L = L0;  msg = zeros(B, g.n_edges);
F = zeros(K, 3, B);
for b = 1:B, F(:, :, b) = core.features(g, L(b, :), 1:K); end
X_all = zeros(K, 8, B, T_max, 'single');  mask_all = false(K, B, T_max);
a_all = zeros(B, T_max);  logp_all = zeros(B, T_max);
active = true(B, 1);  decoded = false(B, 1);  len = T_max * ones(B, 1);
t = 0;
for it = 1:i_max
    available = true(K, B);
    for step = 1:K
        t = t + 1;
        act = find(active)';
        X = core.observe(F(:, :, act), it, i_max, step, K);            % one policy call for all frames
        logit = reshape(core.scores(net, X), K, []);
        logit(~available(:, act)) = -Inf;
        P = exp(logit - max(logit, [], 1));  P = P ./ sum(P, 1);
        for i = 1:numel(act)
            b = act(i);
            c = find(cumsum(P(:, i)) >= U(b, t), 1);
            if isempty(c), c = find(available(:, b), 1, 'last'); end   % rounding: cumsum ends just below 1
            X_all(:, :, b, t) = X((i - 1) * K + (1:K), :);  mask_all(:, b, t) = available(:, b);
            a_all(b, t) = c;  logp_all(b, t) = log(P(c, i));
            [L(b, :), msg(b, :)] = core.update_check(g, L(b, :), msg(b, :), c);
            F(g.overlap{c}, :, b) = core.features(g, L(b, :), g.overlap{c});
            available(c, b) = false;
            if ~any(F(:, 2, b))
                decoded(b) = true;  active(b) = false;  len(b) = t;
            end
        end
        if ~any(active), break; end
    end
    if ~any(active), break; end
end
episode = struct('X', cell(B, 1), 'mask', [], 'a', [], 'logp', [], 'decoded', []);
for b = 1:B
    T = len(b);
    episode(b).X = reshape(X_all(:, :, b, 1:T), K, 8, T);  episode(b).mask = reshape(mask_all(:, b, 1:T), K, T);
    episode(b).a = a_all(b, 1:T);  episode(b).logp = logp_all(b, 1:T);  episode(b).decoded = decoded(b);
end
end


function [net, adam] = ppo_update(core, net, adam, buf, N, K, hp)
% One PPO update over the first N steps of buf (which end on a terminal step).
% Critic values of the rollout, in batches: the weights did not change while it was collected.
net_d = structfun(@extractdata, net, 'UniformOutput', false);
stack = @(id) double(reshape(permute(buf.X(:, :, id), [1 3 2]), K * numel(id), []));  % row k + (b-1)*K
v = zeros(1, N);
for first = 1:hp.minibatch_size:N
    id = first:min(first + hp.minibatch_size - 1, N);
    v(id) = core.value(net_d, stack(id), K)';
end
r = buf.r(1:N);  done = buf.done(1:N);
adv = zeros(1, N);  gae = 0;
for t = N:-1:1                                   % GAE, no bootstrap past an episode end
    if done(t), next_v = 0; gae = 0; else, next_v = v(t + 1); end
    delta = r(t) + hp.gamma * next_v - v(t);
    gae = delta + hp.gamma * hp.gae_lambda * gae;
    adv(t) = gae;
end
ret = adv + v;
adv = (adv - mean(adv)) / (std(adv) + 1e-8);
for epoch = 1:hp.update_epochs
    order = randperm(N);
    for first = 1:hp.minibatch_size:N
        id = order(first:min(first + hp.minibatch_size - 1, N));
        [~, grad] = dlfeval(core.loss, net, stack(id), buf.mask(:, id), buf.a(id), buf.logp(id), ...
                            adv(id), ret(id), hp);
        % clip the global gradient norm
        sq = structfun(@(x) sum(extractdata(x(:)).^2), grad);
        scale = min(1, hp.max_grad_norm / (sqrt(sum(sq)) + 1e-6));
        grad = structfun(@(x) x * scale, grad, 'UniformOutput', false);
        adam.iteration = adam.iteration + 1;
        [net, adam.avg, adam.avg_sq] = adamupdate(net, grad, adam.avg, adam.avg_sq, adam.iteration, hp.lr);
    end
end
end


function save_ckpt(file, net, adam, ep, stats, time)
stats.time = time;
rng_state = rng;
tmp = [file '.tmp.mat'];
save(tmp, 'net', 'adam', 'ep', 'stats', 'rng_state');
movefile(tmp, file);                             % atomic: a kill mid-save can't corrupt it
end
