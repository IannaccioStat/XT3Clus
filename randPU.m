%
%% RANDPU  
%
% Random partition of n objects into c non-empty classes.

function U = randPU(n, c)
    labels = [1:c, randi(c, 1, n - c)];
    labels = labels(randperm(n));
    U = full(sparse(1:n, labels, 1, n, c));
end