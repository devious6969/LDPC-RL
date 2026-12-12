function s = state_4vector(L, CN_neighbors, params)
% STATE_4VECTOR  Q-table row index (1-based) for every check node.
% State of CN i = quantised [max, min, std, mean] of its neighbour VN LLRs.
%   params.statLevels : quantisation levels per feature (q)  -> q^4 states
%   params.statClip   : LLRs clipped to [-statClip, statClip] before binning

q  = params.statLevels;
Lc = params.statClip;
m  = numel(CN_neighbors);
s  = zeros(m,1);
w  = q.^(0:3);                                   % mixed-radix weights

for i = 1:m
    x = L(CN_neighbors{i});
    f = [max(x) min(x) std(x) mean(x)];
    f = min(max(f, -Lc), Lc);                    % clip
    b = floor((f + Lc)/(2*Lc) * q);              % uniform bins over [-Lc, Lc]
    b(3) = floor(f(3)/Lc * q);                   % std >= 0 -> bins over [0, Lc]
    b = min(max(b, 0), q-1);
    s(i) = 1 + b*w';
end

end
