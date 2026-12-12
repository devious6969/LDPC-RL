function BER = Sim_4vector(H,cluster_size,cfgLDPCEnc,Q,CN_neighbors,SNR,R,frames,params,maxnumiter)
% Same as Sim_Reldec except the CN state comes from state_4vector.

ber = zeros(1, frames);
numC = height(H)/cluster_size;

parfor j = 1 : frames
    bits = zeros(cfgLDPCEnc.NumInformationBits,1);
    codeword = ldpcEncode(bits,cfgLDPCEnc);
    tx = 1 - 2*double(codeword);

    sigma = sqrt(1/(2*R*SNR));                         % noise std
    rx = tx + sigma * randn(cfgLDPCEnc.BlockLength,1); % AWGN
    Y_temp = 2*rx/(sigma^2);                           % channel LLRs

    Res = repmat({zeros(cfgLDPCEnc.BlockLength,1)}, 1, numC);
    used = false(1, numC);
    Y_out = Y_temp;

    for u = 1:numC*maxnumiter
        % ---------- STATE → INDEX ----------
        s_new = state_4vector(Y_temp, CN_neighbors, params);

        % ---------- Q LOOKUP ----------
        vals1 = zeros(1, height(H));
        for f = 1:height(H)
            vals1(f) = Q(s_new(f), f);
        end

        % ---------- CLUSTER AGGREGATION ----------
        vals4 = zeros(1, numC);
        for k = 1:numC
            vals4(k) = sum(vals1((k-1)*cluster_size+1 : k*cluster_size));
        end

        % ---------- MASK USED + SELECT BEST ----------
        temp = vals4;
        temp(used) = -inf;
        [~, best_cluster] = max(temp);
        used(best_cluster) = true;

        % ---------- BP UPDATE ----------
        [Y_out, res1] = ldpc_cluster(Y_temp, CN_neighbors, best_cluster, ...
                                     Res{best_cluster}, cluster_size);
        Y_temp = Y_out;
        Res{best_cluster} = res1;

        if mod(u, numC) == 0
            used = false(1, numC);
        end
    end
    output_final_whole = Y_out < 0;
    output_final = output_final_whole(1:cfgLDPCEnc.NumInformationBits);
    ber(j) = biterr(output_final,bits);
end
BER = mean(ber)/cfgLDPCEnc.NumInformationBits;

end
