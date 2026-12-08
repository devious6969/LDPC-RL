function BER = Sim_tanh_mi(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter)
maxStates = params.quantlevls;
m = height(H);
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

    % --- initialize state ---
    current_state = zeros(m, 1);
    s = zeros(m,1);
    for v = 1:height(H)
        % Initial State
        idx1 = CN_neighbors{v};          % neighbor indices
        vals = Y_temp(idx1);                 % extract values

        % ensure row vector
        vals = vals(:)';

        current_state(v) = mean(tanh((vals)));

        % Initilization of states for Episode
        s(v) = min(max(floor((current_state(v) + 1)/2 * maxStates) + 1, 1), maxStates);

    end

    % --- track used clusters ---
    used = false(1, height(H)/cluster_size);

    % --- sequential scheduling ---

    for u = 1:(height(H)/cluster_size)*maxnumiter   % number of clusters

        % ---------- STATE → INDEX ----------

        % ---------- Q LOOKUP ----------
        vals1 = zeros(1, height(H));
        for f = 1:m
            vals1(f) = Q(s(f), f);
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
        current_state = zeros(height(H), 1);
        s = zeros(m,1);
        for v = 1:height(H)
            % Initial State
            idx1 = CN_neighbors{v};          % neighbor indices
            vals = Y_temp(idx1);                 % extract values

            % ensure row vector
            vals = vals(:)';

            current_state(v) = mean(tanh((vals)));

            % Initilization of states for Episode
            s(v) = min(max(floor((current_state(v) + 1)/2 * maxStates) + 1, 1), maxStates);

        end

        if mod(u,height(H)/cluster_size) == 0
            used = false(1, height(H)/cluster_size);
        end
    end
    output_final_whole = Y_out < 0;
    output_final = output_final_whole(1:cfgLDPCEnc.NumInformationBits);
    ber(j) = biterr(output_final,bits);
    j
end
BER = mean(ber)/cfgLDPCEnc.NumInformationBits;
end