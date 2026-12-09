thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(thisDir));

% Create Params Object 
params.alpha = 0.1;
params.beta = 0.9;
params.epsilon = 0.1;
params.lmax = 50;
params.maxStateBits = 11;   % IMPORTANT   10 for P_520 and 11 for WRAN 6 for mackey
params.quantlevls = 32;     % Quant Levels for Tanh_MI
numSamples = 50000;         % Number of Episodes
frames = 100000;              % Number of Frames for inference
cluster_size = 1;           % Number of CN's in a check node
maxnumiter = 5;             % Number of Iterations in one frame


SNR = [0];        % SNR in dB
for i = 1 : length(SNR)
q = train("Reldec","wran_384_256",numSamples,params,SNR(i));

% BER(i) = Sims("Reldec","wran_384_256",frames,params,SNR(i),q,cluster_size,maxnumiter);

end
% for i = 1 : length(SNR)
% q = train("tanh_mi","wran_384_256",numSamples,params,SNR(i));
% 
% % BER1(i) = Sims("tanh_mi","wran_384_256",frames,params,SNR(i),q,cluster_size,maxnumiter);
% 
% end