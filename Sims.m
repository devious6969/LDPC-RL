function BER = Sims(method,code,frames,params,snr,Q,cluster_size,maxnumiter,thisDir)

ext        = '.mat';              % file extension; use '' if none
matricesDir = fullfile(thisDir, 'Matrices');

code_fileName = sprintf('%s%s', num2str(code), ext);
full_code_fileName = fullfile(matricesDir, code_fileName);
load(full_code_fileName,"P","BlockSize");

H = ldpcQuasiCyclicMatrix(BlockSize,P);
cfgLDPCEnc = ldpcEncoderConfig(H);
R = cfgLDPCEnc.NumInformationBits/cfgLDPCEnc.BlockLength;
SNR = 10.^(snr/10);
m = height(H);
n = length(H);

for c = 1:m
    CN_neighbors{c} = find(H(c,:));
end

if method == "Reldec"
    BER = Sim_Reldec(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter);
elseif method == "tanh_mi"
    BER = Sim_tanh_mi(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter);
elseif method == "4-vector"
    BER = Sim_4vector(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter);
end


end