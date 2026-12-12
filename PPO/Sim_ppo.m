function [bit_err, frame_err, step_sum] = Sim_ppo(H, k, net, snr_db, R, frames, maxnumiter)
% SIM_PPO  Decode `frames` all-zero-codeword AWGN frames with a trained PPO scheduler (greedy).
%
% Same channel, noise and BER definition as ../Sim_tanh_mi.m (errors over the first k = information
% bits). Returns counts: information-bit errors, frames with any such error, BP updates used. Each sweep updates every check once, highest-scoring available check first; decoding stops on
% the step the syndrome becomes zero, otherwise after maxnumiter sweeps. parfor over frames.
core = ppo_core();
g = core.graph(H);
K = g.K;  n = g.n;
sigma = sqrt(1 / (2 * R * 10^(snr_db / 10)));
bit_errors = zeros(1, frames);  steps = zeros(1, frames);
parfor j = 1:frames
    L = 2 * (1 + sigma * randn(1, n)) / sigma^2;
    msg = zeros(1, g.n_edges);
    F = core.features(g, L, 1:K);
    decoded = false;  t = 0;                 % as in training: the syndrome is checked after each update
    for it = 1:maxnumiter
        if decoded, break; end
        available = true(K, 1);
        for step = 1:K
            logit = core.scores(net, core.observe(F, it, maxnumiter, step, K));
            logit(~available) = -Inf;
            [~, c] = max(logit);
            available(c) = false;
            [L, msg] = core.update_check(g, L, msg, c);
            F(g.overlap{c}, :) = core.features(g, L, g.overlap{c});
            t = t + 1;
            decoded = ~any(F(:, 2));
            if decoded, break; end
        end
    end
    bit_errors(j) = nnz(L(1:k) < 0);
    steps(j) = t;
end
bit_err = sum(bit_errors);
frame_err = nnz(bit_errors);
step_sum = sum(steps);
end
