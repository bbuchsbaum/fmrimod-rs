% Batch driver. Provider code is unmodified SPM, run by GNU Octave.
% Input is a little-endian float32 NIfTI-1 emitted by native.py.
1;
function provider(folder, mode, full_images)
    original=pwd();
    unwind_protect
        cd(folder);
        param=load('spm-in.txt');
        dims=param(1:3);
        tr=param(4);
        x=load('x.txt');
        [n,p]=size(x);
        S.xY.RT=tr;
        S.xX.X=x;
        S.xX.iB=1;
        S.xX.iG=[];
        S.xX.iH=[];
        S.xX.iC=2:p;
        S.xX.name=arrayfun(@(i) sprintf('regressor%d',i),1:p,'UniformOutput',false);
        S.xX.K=1;
        S.xM=struct('T',[],'TH',zeros(n,1),'I',0,'VM',{[]});
        S.xVi.form=mode;
        if strcmp(mode,'FAST')
            components=spm_Ce('fast',n,tr);
        else
            components=spm_Ce('ar',n,0.2);
        end
        % Equal entries, much faster dense matrix products under Octave.
        S.xVi.Vi=cellfun(@full,components,'UniformOutput',false);
        if full_images
            directory=[mode '-full'];
            mkdir(directory);
            S.swd=fullfile(folder,directory);
            S.xY.VY=spm_vol(fullfile(folder,'input.nii'));
            S=spm_spm(S);
            c=zeros(p,1);
            c(end)=1;
            S.xCon=spm_FcUtil('Set','target','T','c',c,S.xX.xKXs);
            S=spm_contrasts(S,1);
            v=S.xVi.V;
            df=S.xX.erdf;
            beta=spm_read_vols(S.xCon.Vcon);
            stat=spm_read_vols(S.xCon.Vspm);
            se=sqrt(spm_read_vols(S.VResMS)*S.xX.Bcov(end,end));
            cd(folder);
        else
            % Feed exactly the same binary image to spm_est_non_sphericity
            % through its in-memory data interface. Avoid writing residual,
            % coefficient and smoothness volumes for every Monte Carlo map.
            fid=fopen('input.nii','rb','ieee-le');
            fseek(fid,352,'bof');
            y=fread(fid,[prod(dims),n],'single=>double')';
            fclose(fid);
            assert(isequal(size(y),[n,prod(dims)]));
            stub=struct('dim',dims,'mat',eye(4),'dt',[16,0],'n',[1,1],'dat',1,'private',struct());
            volumes=repmat(stub,n,1);
            for i=1:n
                volumes(i).private.dat=y(i,:);
            end
            S.xY.VY=volumes;
            [noise,mask]=spm_est_non_sphericity(S);
            v=full(noise.V);
            assert(all(mask(:)' == (all(y>0,1) & any(diff(y),1))));
            w=spm_sqrtm(spm_inv(v));
            w(abs(w)<=1e-6)=0;
            design=spm_sp('Set',w*x);
            a=spm_sp('x-',design);
            vw=w*v*w';
            [trv,trvv]=spm_SpUtil('trRV',design,vw);
            df=trv^2/trvv;
            transformed=w*y;
            residual=spm_sp('r',design,transformed);
            beta=a(end,:)*transformed;
            se=sqrt((a(end,:)*vw*a(end,:)') * sum(residual.^2,1)/trv);
            stat=beta./se;
        end
        outfile=[mode '-' num2str(full_images) '.bin'];
        fp=fopen(fullfile(folder,outfile),'wb','ieee-le');
        fwrite(fp,[df;v(:,1);beta(:);se(:);stat(:)],'double');
        fclose(fp);
    unwind_protect_cleanup
        cd(original);
    end_unwind_protect
end

addpath(getenv('SPM_DIR'));
spm('defaults','FMRI');
spm_get_defaults('cmdline',true);
assert(strcmp(spm('ver'),'SPM26'));
assert(spm_get_defaults('stats.fmri.ufp')==0.001);
fprintf('READY\n'); fflush(stdout);
while true
    line=fgetl(stdin);
    if ~ischar(line) || isempty(strtrim(line)), break; end
    line=strtrim(line);
    fields=strsplit(line,"\t");
    try
        report=evalc("provider(fields{1},fields{2},str2double(fields{3}))");
        count=regexp(report,'non-sphericity \(([0-9]+) voxels\)','tokens','once');
        if isempty(count), count={'-1'}; end
        fprintf('DONE %s\n',count{1});
    catch problem
        fprintf('ERROR %s',strrep(problem.message,sprintf('\n'),' '));
        for i=1:min(3,numel(problem.stack))
            fprintf(' %s:%d',problem.stack(i).name,problem.stack(i).line);
        end
        fprintf('\n');
    end
    fflush(stdout);
end
