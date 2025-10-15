%%%
%%%
%%  XT3Clus
%%%
%%%
% XT3Clus performs explainable Tucker3 clustering (XT3Clus), a variant of Tucker3
% decomposition which integrates constrains for enhanced interpretability in all modes.
%
% INPUTS:
%   X      - 3-way data array of size (I × J × K)
%   nc     - Number of clusters for mode I (subjects / observations)
%   ncv    - Number of components for mode J (variables)
%   nco    - Number of components for mode K (occasions)
%   dv     - 0 for standard variable mode update, 1 for disjoint 
%   do     - 0 for standard occasion mode update, 1 for disjoint 
%   rndst  - Number of random initializations to attempt
%
% OUTPUTS:
%   Uott   - Optimal cluster membership matrix for mode I (I × nc)
%   Bott   - Optimal component loading matrix for mode J (J × ncv)
%   Vott   - Binary partition matrix for mode J (J × ncv)
%   Cott   - Optimal component loading matrix for mode K (K × nco)
%   Wott   - Binary partition matrix for mode K (K × nco)
%   Fott   - Final (minimum) objective function value
%   Yott   - Cluster centroids matrix in the reduced space
%
%% MODEL: X_a = U * Y_a * (C ⊗ B)' + E_a
function [Uott, Bott, Vott, Cott, Wott, Fott, Yott]= XT3Clus(X,nc,ncv,nco,dv,do,rndst)
    epsilon = 1e-10;
    [I, J, K]= size(X);
    G =nc; Q=ncv; H=nco;
    
    % X_{I,JK} and Z_{I,JK}
    Xa = reshape(X,I,[]);
    Za = zscore(Xa,1);
    
    % reshape Z_{I,JK} into Z_{I,J,K}
    Z = reshape(Za,[I J K]);
    
    % Z_{J,KI}
    Zb = reshape(permute(Z, [2 3 1]), J, []);
    
    % Z_{K,IJ}
    Zc = reshape(permute(Z, [3 1 2]), K, []);
    
    Fott = Inf; % objective function has to be minimized
    st = trace(Za'*Za); % total deviance

    for iter = 1:rndst
        %initialize objective function
        fcurr = Inf;

        % initialize V and B 
        V = randPU(J,Q);
        B = zeros(J,Q);
        for q = 1:Q
            n = sum(V(:,q));
            pos = V(:,q)==1;
            B(pos,q)=1/sqrt(n);
        end
        
        % initialize W and C 
        W = randPU(K,H);
        C = zeros(K,H);
        for h = 1:H
            n = sum(W(:,h));
            pos = W(:,h)==1;
            C(pos,h)=1/sqrt(n);
        end
        
        
        % initialize U, Hu and Y
        U = randPU(I,G);
        
        [U,Y]=kmeanss(Za*kron(C,B),U);
        Hu = U*pinv(U'*U)*U';

        conv = false;

        while ~conv
            
            % update of B
            if dv == 0
                
                rbv = Zb*kron(Hu,C);
                crbv = cov(rbv')*G*H;
                [B, ~] = eigs(crbv);
                B = B(:,1:Q);

            else
                
                % disjoint update B
                [V,B]=disjoint_update_B(Za,Y,st,Zb,U,Hu,V,B,C);
                
            end

            % update of C
            if do == 0

                rcv = Zc*kron(B,Hu);
                crcv = cov(rcv')*Q*G;
                [C,~] = eigs(crcv);
                C = C(:,1:H);
            else

                [W, C] = disjoint_update_C(Za,Y,st,Zc,U,Hu,B,W,C);

            end

            % update of Y, U and Hu
            ra = Za*kron(C,B);
            [U,Y ]=kmeanss(ra,U);
            Hu = U*pinv(U'*U)*U';

            % udpate fobj
            dif = Za - U*Y*kron(C,B)';
            fnew = trace(dif'*dif)/st;
            
            % convergence check for this while iteration
            if fnew<fcurr-epsilon
                fcurr = fnew;
                U_best = U;
                B_best = B;
                V_best = V;
                C_best = C;
                W_best = W;
                Y_best = Y;
          
            else
                conv = true;
                
            end

        end % while
        
        if fcurr < Fott-epsilon
            Fott = fcurr;
            Uott = U_best;
            Bott = B_best;
            Vott = V_best;
            Cott = C_best;
            Wott = W_best;
            Yott = Y_best;
            disp(sprintf('XT3Clus - Objective updated at iteration %g with value %g', iter, fcurr))
        end

    end % iterations
end % function