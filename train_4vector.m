function Q = train_4vector(L_set, H, CN_neighbors, params)
% Same as train_RELDEC (actions, BP update, reward, Q update) except the
% CN state: quantised [max, min, std, mean] of neighbour LLRs (state_4vector).

alpha   = params.alpha;
beta    = params.beta;
epsilon = params.epsilon;
lmax    = params.lmax;
maxStates = params.statLevels^4;

[m, n] = size(H);
numClusters = m;

Q = zeros(maxStates, numClusters);
N = length(L_set);
tic;

for idx = 1:N

    L = L_set{idx}(:)';

    % Creating Residue Vectors for BP Algorithm
    res = cell(1, m);
    for i = 1 : m
        res{i} = zeros(1,numel(CN_neighbors{i}));
    end

    % Initial state of every CN
    s = state_4vector(L, CN_neighbors, params);

    % Possible Actions in the current state
    vals1 = zeros(1, m);
    for i = 1:m
        vals1(i) = Q(s(i), i);
    end

    % start of an episode
    for l = 1:lmax
        %% -------- ACTION --------
        if rand < epsilon
            a = randi(numClusters);
        else
            [~, a] = max(vals1);
        end
        %% -------- CN → VN (exact BP) --------
        Lmax = 30;   maxT = 1 - 1e-12;
        idx2  = CN_neighbors{a};
        vals2 = L(idx2) - res{a};
        vals2 = min(max(vals2, -Lmax), Lmax);              % clip incoming LLRs
        t     = tanh(vals2(:).' ./ 2);
        pre   = cumprod([1, t(1:end-1)]);                  % product of terms before k
        suf   = fliplr(cumprod([1, fliplr(t(2:end))]));    % product of terms after k
        p     = reshape(pre .* suf, size(vals2));          % product of all except k, no division
        p     = min(max(p, -maxT), maxT);                  % keep |p| < 1 so atanh is finite
        res{a}  = 2*atanh(p);
        L(idx2) = vals2 + res{a};

        %% -------- REWARD (same as RELDEC) --------
        % fraction of a's neighbour bits that hard-decide to 0 (all-zero codeword)
        reward = nnz(L(idx2) >= 0) / numel(idx2);

        %% -------- NEW STATE --------
        s_new = state_4vector(L, CN_neighbors, params);
        for i = 1:m
            vals1(i) = Q(s_new(i), i);
        end

        %% -------- Q UPDATE --------
        Q(s(a),a) = (1-alpha)*Q(s(a),a) + ...
                 alpha*(reward + beta*max(vals1));

        s = s_new;
    end

    %% -------- PROGRESS --------
    if mod(idx,1000) == 0
        elapsed = toc;
        rate = idx / elapsed;
        remaining = (N - idx) / rate;
        fprintf('Episode %d/%d (%.2f%%) | ETA: %.1fs\n', ...
            idx, N, 100*idx/N, remaining);
    end

end
