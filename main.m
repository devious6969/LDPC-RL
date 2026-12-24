thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(thisDir));

% Create Params Object 
params.alpha = 0.1;
params.beta = 0.9;
params.epsilon = 0.1;
params.lmax = 50;
params.maxStateBits = 1;   % IMPORTANT   10 for P_520 and 11 for WRAN 6 for mackey
params.quantlevls = 32;     % Quant Levels for Tanh_MI
params.statLevels = 8;      % 4-vector: quant levels per feature (q^4 states)
params.statClip = 20;       % 4-vector: LLR clip range for binning
numSamples = 50000;         % Number of Episodes
frames = 100000;              % Number of Frames for inference
cluster_size = 1;           % Number of CN's in a check node
maxnumiter = 5;             % Number of Iterations in one frame


% SNR = [0 1 2 3 4 5];% SNR in dB
SNR = [-1 -0.5];
BER = zeros(size(SNR));


% for i = 1 : length(SNR)
% q = train("4-vector","wran_384_256",numSamples,params,SNR(i));
% 
% BER(i) = Sims("4-vector","wran_384_256",frames,params,SNR(i),q,cluster_size,maxnumiter);
% 
% end

% figure;
% semilogy(SNR, BER, '-o', 'LineWidth', 1.5);
% grid on;
% xlabel('SNR (dB)');
% ylabel('Bit Error Rate (BER)');

% save result csv

% results = table(SNR(:), BER(:), 'VariableNames', {'SNR_dB', 'BER'});
% writetable(results, fullfile(thisDir, '4vector_ber_results.csv'));

for i = 1 : length(SNR)
q = train("Reldec","BG2_520_100",numSamples,params,SNR(i),thisDir);

BER1(i) = Sims("Reldec","BG2_520_100",frames,params,SNR(i),q,cluster_size,maxnumiter,thisDir);

end


% for i = 1 : length(SNR)
% q = train("tanh_mi","wran_384_256",numSamples,params,SNR(i));
% 
% % BER1(i) = Sims("tanh_mi","wran_384_256",frames,params,SNR(i),q,cluster_size,maxnumiter);
% 
% end