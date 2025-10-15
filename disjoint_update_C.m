%%%
%%%
%%  THE FOLLOWING FUNCTION EVALUATES C DISJOINTLY
%%%
%%%

function [Wott, Cott] = disjoint_update_C(Za,Y,st,Zc,U,Hu,B,W,C)

G = size(U,2); Q = size(B,2);
[K,H] = size(W);

Sigma = cov(kron(B,Hu)'*Zc')*G*Q;
UY = U*Y;

iH=eye(H);
Wcurr=W; W0=W; Wott=W;
Ccurr=C; C0=C; Cott=C;

dif = Za - UY*kron(C,B)';
fcurr = sum(dif(:).^2) / st; f0=fcurr; fott=fcurr;

epsilon = 1e-10;
conv = false;

while ~conv

    for k=1:K

        q = find(W0(k,:)==1); % check current position of k (component q)
        
        if sum(W0(:,q))==1 % if alone

            continue % next occasion

        else % if not alone
            
            for h=1:H % for each component

                if h == q
                    continue;  % skip current component q
                end
                W = W0; C = C0; % return to previous optimum
                W(k,:)=iH(h,:); % move k in h
                
                % update new component
                Sh = find(W(:,h)==1); % find occasions in h
                C(:,h)=zeros(K,1); % empty h
                [C(Sh,h),~]=eigs(Sigma(Sh,Sh),1); % assign contributions
                
                % update old component
                Sq = find(W(:,q)==1); % find occasions in q
                C(:,q)=zeros(K,1);

                if numel(Sq)==1
                    
                    C(Sq,q)=1;

                else

                    [C(Sq,q),~]= eigs(Sigma(Sq,Sq),1); % assign contributions

                end

                % objective function
                dif = Za - UY*kron(C,B)';
                fnew = sum(dif(:).^2) / st;
                
                if fnew<fcurr-epsilon
                    Ccurr = C;
                    Wcurr = W;
                    fcurr = fnew;
                end
                
            end 
            
            C0=Ccurr;
            W0=Wcurr;
            f0=fcurr;

        end % components (k is allocated)
           
    end % occasions

    % while convergence
    if f0<fott-epsilon
        fott=f0;
        Cott=C0;
        Wott=W0;
    else
        conv = true;
    end

end % while
end