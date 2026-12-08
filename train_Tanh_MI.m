function Q = train_Tanh_MI(L_set, H, CN_neighbors, params)

alpha   = params.alpha;
beta    = params.beta;
epsilon = params.epsilon;
lmax    = params.lmax;

[m, n] = size(H);
maxStates = params.quantlevls;
numClusters = m;

% Q = 0.01 * rand(maxStates, numClusters);   % avoid symmetry lock
Q = zeros(maxStates, m);
N = length(L_set);
tic;

for idx = 1:N

    L = L_set{idx}(:)';   % column
    current_state = zeros(m, 1);
    s = zeros(m,1);
    for i = 1:m
        % Initial State
        idx1 = CN_neighbors{i};          % neighbor indices
        vals = L(idx1);                 % extract values

        % ensure row vector
        vals = vals(:)';

        current_state(i) = mean(tanh((vals))); 

        % Initilization of states for Episode
        s(i) = min(max(floor((current_state(i) + 1)/2 * maxStates) + 1, 1), maxStates);

    end
    
    
    % Creating Residue Vectors for BP Alogorithm
    for i = 1 : m
        res{i} = zeros(1,numel(CN_neighbors{i}));
    end
    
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
        %% -------- calculating current mutual inforamtion of the cluster --------
        idx2 = CN_neighbors{a};
        x = L(idx2);
        mi_prev = mean(Jfun(sqrt(max(2*x, 0))));   % FIX: sigma = sqrt(2*LLR), not raw LLR
        %% -------- CN → VN (exact BP) --------
        idx2 = CN_neighbors{a};          
        vals2 = L(idx2)- res{a};
        temp = tanh(vals2./2);
        prodLq = prod(temp);  
        res{a} = 2*atanh(prodLq ./ temp);
        L(idx2) = vals2 + res{a};
        %% -------- calculating current mutual inforamtion of the cluster --------
        idx2 = CN_neighbors{a};
        x = L(idx2);
        mi_new = mean(Jfun(sqrt(max(2*x, 0))));   % FIX: sigma = sqrt(2*LLR), not raw LLR
        %% -------- NEW STATE --------
        current_state_updated = zeros(m, 1);
        s_new = zeros(m,1);
        for i = 1:m
            idx1 = CN_neighbors{i};          % neighbor indices
            vals = L(idx1);                 % extract values

            % ensure row vector
            vals = vals(:)';
            
            current_state_updated(i) = mean(tanh((vals)));

            % Initilization of states for Episode
            s_new(i) = min(max(floor((current_state_updated(i) + 1)/2 * maxStates) + 1, 1), maxStates);
            
        end

        %% -------- REWARD --------
        reward = mi_new - mi_prev;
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

end