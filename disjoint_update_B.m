%%%
%%%
%%  THE FOLLOWING FUNCTION EVALUATES B DISJOINTLY
%%%
%%%

function [Vott, Bott] = disjoint_update_B(Za,Y,st,Zb,U,Hu,V,B,C)

G = size(U,2); H = size(C,2);
[J,Q] = size(V);

Sigma = cov(kron(Hu,C)'*Zb')*G*H;
UY = U*Y;

iQ=eye(Q);
Vcurr=V; V0=V; Vott=V;
Bcurr=B; B0=B; Bott=B;

dif = Za - UY*kron(C,B)';
fcurr = sum(dif(:).^2) / st; f0=fcurr; fott=fcurr;

epsilon = 1e-10;
conv = false;

while ~conv

    for j=1:J

        h = find(V0(j,:)==1); % check current position of j (component h)
        
        if sum(V0(:,h))==1 % if alone

            continue % next variable

        else % if not alone
            
            for q=1:Q % for each component

                if q == h
                    continue;  % skip current component h
                end
                V = V0; B = B0; % return to previous optimum
                V(j,:)=iQ(q,:); % move j in q
                
                % update component q
                Sq = find(V(:,q)==1); % find variables in q
                B(:,q)=zeros(J,1); % empty q
                [B(Sq,q),~]=eigs(Sigma(Sq,Sq),1); % assign contributions
                
                % update component h
                Sh = find(V(:,h)==1); % find variables in h
                B(:,h)=zeros(J,1);

                if numel(Sh)==1
                    
                    B(Sh,h)=1;

                else

                    [B(Sh,h),~]= eigs(Sigma(Sh,Sh),1); % assign contributions

                end

                % objective function
                dif = Za - UY*kron(C,B)';
                fnew = sum(dif(:).^2) / st;
                
                if fnew<fcurr-epsilon
                    Bcurr = B;
                    Vcurr = V;
                    fcurr = fnew;
                end
                
            end 
            
            B0=Bcurr;
            V0=Vcurr;
            f0=fcurr;

        end % components (j is allocated)
           
    end % variables

    % while convergence
    if f0<fott-epsilon
        fott=f0;
        Bott=B0;
        Vott=V0;
    else
        conv = true;
    end

end % while
end