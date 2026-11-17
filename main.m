thisDir = fileparts(mfilename('fullpath'));
addpath(genpath(thisDir));

% Create Params Object 
params.alpha = 0.1;
params.beta = 0.9;
params.epsilon = 0.1;
params.lmax = 50;
params.maxStateBits = 11;   % IMPORTANT   10 for P_520 and 11 for WRAN 6 for mackey
params.quantlevls = 32;
numSamples = 15000;

SNR = [0];
for i = 1 : length(SNR)
q = train("tanh_mi","wran_384_256",numSamples,params,SNR(i));



end