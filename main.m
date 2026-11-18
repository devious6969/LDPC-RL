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
frames = 1000;
cluster_size = 1;
maxnumiter = 5;


SNR = [0 1 2 3 4 5];
for i = 1 : length(SNR)
q = train("Reldec","wran_384_256",numSamples,params,SNR(i));

BER(i) = Sims("Reldec","wran_384_256",frames,params,SNR(i),q,cluster_size,maxnumiter);

end