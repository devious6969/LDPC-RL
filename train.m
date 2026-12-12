function [outputArg1] = train(method,code,numSamples,params,snr)

% check_file_exists.m
% Checks whether a file named <wran>_snr_<i>.<ext> is present.
% "wran" and "i" come from variables; "snr" is fixed text.

clc;

% ---- Inputs (edit these) ----
folderPath = '/Users/rithvik/Documents/hnrs/LDPC-RL/q_tables';   % folder where the files are change accordingly to the path             
% first part of the name (text or number)
i_val      = snr;                   % index part (avoid naming it i: i is the imaginary unit)
ext        = '.mat';              % file extension; use '' if none

% ---- Build the file name ----
fileName     = sprintf('%s_%s_snr_%s_%s_%s%s',num2str(method), num2str(code), num2str(i_val),num2str(numSamples),num2str(params.lmax), ext);
fullFileName = fullfile(folderPath, fileName);

% ---- Check a single file ----
if exist(fullFileName, 'file') == 2
    fprintf('File FOUND: %s\n', fullFileName);
    load(fullFileName,'q');
    outputArg1 = q;
    % data = load(fullFileName);   % use the file here if needed
else
    path = '/Users/rithvik/Documents/hnrs/LDPC-RL/Matrices';
    code_fileName = sprintf('%s%s',num2str(code), ext);
    full_code_fileName = fullfile(path,code_fileName);
    load(full_code_fileName,"P","BlockSize");
    
    H = ldpcQuasiCyclicMatrix(BlockSize,P);
    cfgLDPCEnc = ldpcEncoderConfig(H);
    R = cfgLDPCEnc.NumInformationBits/cfgLDPCEnc.BlockLength;
    m = height(H);
    n = length(H);
    %% ---------------- PRECOMPUTE GRAPH ----------------
    CN_neighbors = cell(m,1);

    for c = 1:m
        CN_neighbors{c} = find(H(c,:));
    end

    snr = 10.^(snr/10);
    L_set = cell(numSamples,1);
    sigma = sqrt(1/(2*R*snr));

    for i = 1:numSamples
        rx = 1 +  sigma*randn(1,cfgLDPCEnc.BlockLength);
        L_set{i} = 2*rx/(sigma^2);
    end
   if method == "Reldec"
       q = train_RELDEC(L_set, H, CN_neighbors, params);
   elseif method == "tanh_mi"
       q = train_Tanh_MI(L_set, H, CN_neighbors, params);
   elseif method == "4-vector"
       q = train_4vector(L_set, H, CN_neighbors, params);
   end
   outputArg1 = q;
   pathname     = "/Users/rithvik/Documents/hnrs/LDPC-RL/q_tables";
   fileName     = sprintf('%s_%s_snr_%s_%s_%s%s',num2str(method), num2str(code), num2str(i_val),num2str(numSamples),num2str(params.lmax), ext);
   fullFileName = fullfile(pathname, fileName);
   save(fullFileName,"q")

end

end