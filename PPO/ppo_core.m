function core = ppo_core()
% PPO_CORE  Pieces shared by train_PPO and Sim_ppo, returned as function handles:
%
%   core = ppo_core();  g = core.graph(H);  ...
%
% Features of a frame are a K x 3 matrix F (see features); observe stacks several frames.
%
% Cluster size 1: cluster k is check node k (K = 128 on WRAN). Each sweep updates every check once and
% the policy chooses the order. All state is updated incrementally: after updating check c only the
% LLRs of c's variables change, so only the checks that share a variable with c (g.overlap{c}) need
% new features, and only c's edges carry new messages.
core.graph        = @graph;
core.update_check = @update_check;
core.features     = @features;
core.observe      = @observe;
core.scores       = @scores;
core.value        = @value;
core.init_net     = @init_net;
core.loss         = @loss;
end


% ---- code graph (once per code) ----
function g = graph(H)
% g.vars{c}: variable nodes of check c; g.edges{c}: positions of c's edges in the edge-indexed
% message vector; g.overlap{c}: checks sharing a variable with c (c included).
% g.NB (K x max degree) lists each check's variables, padded with n + 1; g.pad marks the padding.
H = logical(H);
[K, n] = size(H);
g.K = K;  g.n = n;
g.vars = cell(K, 1);  g.edges = cell(K, 1);  g.overlap = cell(K, 1);
deg = full(sum(H, 2));
g.n_edges = sum(deg);
g.NB = (n + 1) * ones(K, max(deg));
first = [0; cumsum(deg)];
for c = 1:K
    g.vars{c} = find(H(c, :));
    g.edges{c} = first(c) + (1:deg(c));
    g.NB(c, 1:deg(c)) = g.vars{c};
    g.overlap{c} = find(any(H(:, g.vars{c}), 2))';
end
g.deg = deg;
g.pad = g.NB == n + 1;
end


% ---- belief propagation: one check ----
function [L, msg] = update_check(g, L, msg, c)
% Check-to-variable update of check c, the same rule as ldpc_bp/ldpc_cluster.m (phi form, magnitude
% capped at 30), but touching only c's edges and variables. L: 1 x n posterior LLRs; msg: 1 x n_edges.
v = g.vars{c};  e = g.edges{c};
q = L(v) - msg(e);                       % variable-to-check messages
x = abs(q);  sgn = sign(q);
phi_x = log1p(2 ./ expm1(x));
sum_phi_excl = sum(phi_x) - phi_x;
mag = log1p(2 ./ expm1(sum_phi_excl));
mag(sum_phi_excl == 0) = 30;
mag(~isfinite(mag)) = 30;
r = prod(sgn) .* sgn .* min(mag, 30);
msg(e) = r;
L(v) = q + r;
end


% ---- per-check features ----
function F = features(g, L, rows)
% Raw features of the checks in rows, one row each (all checks: rows = 1:g.K):
%   F(:, 1) = mean tanh(L) over the check's variables     (the tanh-MI state, unquantised)
%   F(:, 2) = 1 if the check is unsatisfied (hard decisions L < 0)
%   F(:, 3) = min |tanh(L/2)| over the check's variables
% After updating check c only the rows g.overlap{c} change.
Lx = [L(:)', 0];                         % Lx(n + 1) = 0 backs the padding of g.NB
Lx = Lx(g.NB(rows, :));
w = abs(tanh(Lx / 2));  w(g.pad(rows, :)) = Inf;
F = [sum(tanh(Lx), 2) ./ g.deg(rows), ...   % tanh(0) = 0: padding adds nothing
     mod(sum(Lx < 0, 2), 2), ...            % padding is 0, never < 0
     min(w, [], 2)];
end


function X = observe(F, it, i_max, step, K)
% Observations of B frames at the same (iteration, step): F is K x 3 x B (features of each frame),
% X is K*B x 8 with row k + (b-1)*K = check k of frame b:
%   5 per-check columns [mean tanh, unsat, weakest, z-scored mean tanh, z-scored weakest]
%   (z-scored across the frame's checks), then 3 global columns repeated on each of the frame's rows:
%   (it-1)/i_max, (step-1)/K, fraction of the frame's checks unsatisfied.
B = size(F, 3);
z = @(x) (x - mean(x, 1)) ./ (std(x, 1, 1) + 1e-6);
m = reshape(F(:, 1, :), K, B);  u = reshape(F(:, 2, :), K, B);  w = reshape(F(:, 3, :), K, B);
G = [repmat([(it - 1) / i_max; (step - 1) / K], 1, B); mean(u, 1)];      % 3 x B
X = [m(:), u(:), w(:), reshape(z(m), [], 1), reshape(z(w), [], 1), repelem(G', K, 1)];
end


% ---- network ----
% Actor: one MLP shared by all checks, 8 -> 32 -> 32 -> 1 (tanh), a score per check; softmax over the
% checks still available this sweep. Critic: shared 8 -> 32 -> 32 embedding averaged over checks, joined
% with the 3 global features, -> 32 -> 1.
function net = init_net(hidden, D)
% PyTorch nn.Linear default init: uniform in +-1/sqrt(fan_in). Uses the global random stream.
u = @(r, c, fan) (2 * rand(r, c) - 1) / sqrt(fan);
net.W1 = u(hidden, D, D);                net.b1 = u(1, hidden, D);
net.W2 = u(hidden, hidden, hidden);      net.b2 = u(1, hidden, hidden);
net.W3 = u(1, hidden, hidden);           net.b3 = u(1, 1, hidden);
net.E1 = u(hidden, D, D);                net.c1 = u(1, hidden, D);
net.E2 = u(hidden, hidden, hidden);      net.c2 = u(1, hidden, hidden);
net.C1 = u(hidden, hidden + 3, hidden + 3);  net.d1 = u(1, hidden, hidden + 3);
net.C2 = u(1, hidden, hidden);           net.d2 = u(1, 1, hidden);
end


function S = scores(net, X)
% Actor scores, one row per row of X (X: rows x D).
S = tanh(tanh(X * net.W1' + net.b1) * net.W2' + net.b2) * net.W3' + net.b3;
end


function V = value(net, X, K)
% Critic values of B observations stacked as K*B rows of X (row k + (b-1)*K is check k of observation b).
B = size(X, 1) / K;
E = tanh(tanh(X * net.E1' + net.c1) * net.E2' + net.c2);       % K*B x hidden
E_mean = reshape(mean(reshape(E, K, B, []), 1), B, []);         % B x hidden
G = X(1:K:end, end-2:end);                                      % B x 3 global features
V = tanh([E_mean, G] * net.C1' + net.d1) * net.C2' + net.d2;    % B x 1
end


function [total, grad] = loss(net, X, mask, a, old_logp, adv, ret, hp)
% PPO loss on a minibatch of B observations; call through dlfeval with net a struct of dlarrays.
%   X: K*B x D (stacked as in value)   mask: K x B, true = available   a: 1 x B chosen checks
%   old_logp, adv, ret: 1 x B
% loss = -mean(min(ratio*A, clip(ratio)*A)) + vf_coef*mean((V - R)^2) - ent_coef*mean(entropy)
[K, B] = size(mask);
S = reshape(scores(net, X), K, B) - 1e9 * ~mask;     % used checks: probability 0 (finite, so 0*log = 0)
logP = S - log(sum(exp(S - max(S, [], 1)), 1)) - max(S, [], 1);   % log-softmax over each column
P = exp(logP);
logp = logP(a + (0:B-1) * K);
ratio = exp(logp - old_logp);
clipped = min(max(ratio, 1 - hp.clip_eps), 1 + hp.clip_eps);
policy_loss = -mean(min(ratio .* adv, clipped .* adv));
entropy = mean(-sum(P .* logP, 1));
value_loss = mean((value(net, X, K)' - ret).^2);
total = policy_loss + hp.vf_coef * value_loss - hp.ent_coef * entropy;
grad = dlgradient(total, net);
end
