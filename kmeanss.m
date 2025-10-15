%
%% K-meanss
%
% Single update of K-means from previous allocations

function [U,Y] = kmeanss(X,U,maxiter)
    
    if nargin<3 , maxiter = 20; end

    [I,G]= size(U);

    for iter = 1:maxiter

        % step 1: new centroids evaluation
        nk = sum(U, 1);                     % cluster sizes
        Y = (U' * X) ./ max(nk', 1);        % avoid division by 0

        
        % Handle empty clusters
        empty = nk == 0;
        if any(empty)
            % Reinitialize empty centroids to random data points
            Y(empty, :) = X(randi(I, sum(empty), 1), :);
        end

        % step 2: new assignments
        D = pdist2(X, Y, 'squaredeuclidean'); 
        [~, idx] = min(D, [], 2);             
        Unew = full(sparse(1:I, idx, 1, I, G));
    
        % step 3: objective function
        if isequal(U, Unew)
            break
        end
        U = Unew;
    end
end


    