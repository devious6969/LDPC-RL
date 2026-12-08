function Q = train_RELDEC(L_set, H, CN_neighbors, params)

alpha   = params.alpha;
beta    = params.beta;
epsilon = params.epsilon;
lmax    = params.lmax;
maxStates = 2^params.maxStateBits;

[m, n] = size(H);
numClusters = m;


% Q = 0.01 * rand(maxStates, numClusters);   % avoid symmetry lock
Q = zeros(maxStates, numClusters);
N = length(L_set);
tic;

for idx = 1:N

    L = L_set{idx}(:)';   % column
    current_state = zeros(m, params.maxStateBits);
    for i = 1:m
        % Initial State
        idx1 = CN_neighbors{i};          % neighbor indices
        vals = L(idx1);                 % extract values

        % ensure row vector
        vals = vals(:)';

        k = min(length(vals), params.maxStateBits);

        % copy first k elements
        current_state(i,1:k) = vals(1:k);

        % remaining elements already zero (no need to fill)

    end
    %  Hard Decoded State
    state_hard = current_state < 0;
    % Creating Residue Vectors for BP Alogorithm
    for i = 1 : m
        res{i} = zeros(1,numel(CN_neighbors{i}));
    end
    % Initilization of states for Episode
    % bin2dec for Q indexing
    pow2vec = 2.^(params.maxStateBits-1:-1:0);
    s = 1 + state_hard * pow2vec';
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
        %% -------- NEW STATE --------
        current_state_updated = zeros(m, params.maxStateBits);
        for i = 1:m
            idx1 = CN_neighbors{i};          % neighbor indices
            vals = L(idx1);                 % extract values

            % ensure row vector
            vals = vals(:)';

            k = min(length(vals), params.maxStateBits);

            % copy first k elements
            current_state_updated(i,1:k) = vals(1:k);

            % remaining elements already zero (no need to fill)

        end
        %  Hard Decoded State
        state_hard_updated = current_state_updated < 0;

        %% -------- REWARD --------
        reward = (nnz(state_hard_updated(a,:) == 0)-(params.maxStateBits-length(CN_neighbors{a})))/(length(CN_neighbors{a}));
        % bin2dec for Q indexing fr updated state
        s_new = 1 + state_hard_updated*pow2vec';
        % Possible Actions in the current state
        for i = 1:m
            vals1(i) = Q(s_new(i), i);
        end
        %% -------- Q UPDATE --------
        Q(s(a),a) = (1-alpha)*Q(s(a),a) + ...
                 alpha*(reward + beta*max(vals1));

        % State update for next iteration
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