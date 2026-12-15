function BER = Sim_Reldec(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter)

D = parallel.pool.DataQueue;

progress = 0;
updateStep = 100; % Update every 1%
afterEach(D, @updateProgress);
% Print initial status and record exact character length for clean overwriting
numDigits = length(num2str(frames));
fmtStr = sprintf('%%%dd / %%%dd (%%3d%%%%)', numDigits, numDigits);
fprintf('SNR = %.2f dB | Progress: ', 10*log10(SNR));
lastStr = sprintf(fmtStr, 0, frames, 0);
fprintf('%s', lastStr);

ber = zeros(1,frames);

parfor j = 1 : frames
    bits = zeros(cfgLDPCEnc.NumInformationBits,1);
    codeword = ldpcEncode(bits,cfgLDPCEnc);
    tx = 1 - 2*double(codeword);

    % Noise standard deviation
    sigma = sqrt(1/(2*R*SNR));

    % AWGN
    noise = sigma * randn(cfgLDPCEnc.BlockLength,1);

    % Received symbols
    rx = tx + noise;

    % Channel LLRs
    soft_demodulated_output = 2*rx/(sigma^2);
    Res = repmat({zeros(cfgLDPCEnc.BlockLength,1)}, 1, height(H)/cluster_size);
    Y_temp = soft_demodulated_output;

    current_state = zeros(height(H), params.maxStateBits);

    for v = 1:height(H)
        idx1 = CN_neighbors{v};
        vals = Y_temp(idx1);
        vals = vals(:)';

        w = min(length(vals), params.maxStateBits);
        current_state(v,1:w) = vals(1:w);
    end

    % --- hard decision ---
    state_hard_updated = current_state < 0;

    % --- track used clusters ---
    used = false(1, height(H)/cluster_size);

    % --- precompute powers (faster) ---
    pow2vec = 2.^(params.maxStateBits-1:-1:0);

    % --- sequential scheduling ---

    for u = 1:(height(H)/cluster_size)*maxnumiter   % number of clusters

        % ---------- STATE → INDEX ----------
        s_new = 1 + state_hard_updated * pow2vec';

        % ---------- Q LOOKUP ----------
        vals1 = zeros(1, height(H));
        for f = 1:height(H)
            vals1(f) = Q(s_new(f), f);
        end

        % ---------- CLUSTER AGGREGATION ----------
        vals4 = zeros(1, height(H)/cluster_size);
        for k = 1:height(H)/cluster_size
            start_idx = (k-1)*cluster_size + 1;
            end_idx   = k*cluster_size;
            vals4(k) = sum(vals1(start_idx:end_idx));
        end

        % ---------- MASK USED CLUSTERS ----------
        temp = vals4;
        temp(used) = -inf;

        % ---------- SELECT BEST CLUSTER ----------
        [~, best_cluster] = max(temp);
        % mark cluster as used
        used(best_cluster) = true;

        % ---------- BP UPDATE ----------
        [Y_out, res1] = ldpc_cluster(...
            Y_temp, CN_neighbors, best_cluster, ...
            Res{best_cluster}, cluster_size);

        Y_temp = Y_out;
        Res{best_cluster} = res1;

        % ---------- UPDATE STATE AFTER ACTION ----------
        current_state = zeros(height(H), params.maxStateBits);

        for v = 1:height(H)
            idx1 = CN_neighbors{v};
            vals = Y_temp(idx1);
            vals = vals(:)';

            w = min(length(vals), params.maxStateBits);
            current_state(v,1:w) = vals(1:w);
        end

        state_hard_updated = current_state < 0;
        if mod(u,height(H)/cluster_size) == 0
            used = false(1, height(H)/cluster_size);
        end
    end
    output_final_whole = Y_out < 0;
    output_final = output_final_whole(1:cfgLDPCEnc.NumInformationBits);
    ber(j) = biterr(output_final,bits);

    send(D, 1);
end
BER = mean(ber)/cfgLDPCEnc.NumInformationBits;

    function updateProgress(~)
        progress = progress + 1;
        if mod(progress, updateStep) == 0 || progress == frames
            pct = round((progress / frames) * 100);
            newStr = sprintf(fmtStr, progress, frames, pct);
            fprintf([repmat('\b', 1, length(lastStr)), '%s'], newStr);
            lastStr = newStr;
        end
    end

end