% Export one complete FSA frame at a time via the acquisition-specific decoder.
% Python passes paths through the environment so quoting of Windows paths is safe.
src = getenv('SOS_INPUT'); dest = getenv('SOS_TMP');
s = load(src);
assert(isfield(s,'RcvData') && iscell(s.RcvData) && numel(s.RcvData)==1, ...
    'Expected one Verasonics RcvData cell.');
assert(contains(lower(s.Trans.name),'l12-3'), 'Expected L12-3v acquisition.');
n = size(s.RcvData{1},3);
fprintf('Probe %s. Stored RF buffer [rows, channels, frames] = [%d %d %d].\n',...
    s.Trans.name,size(s.RcvData{1},1),size(s.RcvData{1},2),n);
if strcmp(getenv('SOS_INSPECT'),'1'), return; end
loaderDir = getenv('SOS_LOADER');
if ~isempty(loaderDir), addpath(loaderDir); end
assert(exist('ProcessDataFSA_L12_3v','file')==2, ...
    'Supply --loader-dir pointing to Stanford ProcessDataFSA_L12_3v.m.');
which ProcessDataFSA_L12_3v
idx = 1:n;
if ~strcmp(getenv('SOS_FRAMES'),'all'), idx=str2double(getenv('SOS_FRAMES')); end
assert(all(idx>=1 & idx<=n),'Requested frame exceeds stored frame count.');
buffer=s.RcvData{1}; s.RcvData={}; descriptors=s.Receive;
for k=idx
    s.RcvData={buffer(:,:,k)}; s.P.numFrames=1;
    if isfield(s.Resource,'RcvBuffer'), s.Resource.RcvBuffer(1).numFrames=1; end
    if isfield(descriptors,'framenum')
        ids=[descriptors.framenum]; selected=ids==k;
        if all(ids==1), selected=ids==1; end % shared descriptor template
        assert(any(selected),'No receive descriptors for this frame.');
        s.Receive=descriptors(selected); [s.Receive.framenum]=deal(1);
    end
    scratch=fullfile(dest,'one_acquisition.mat');
    save(scratch,'-struct','s','-v7.3');
    [channelData,~,t,apt]=ProcessDataFSA_L12_3v(scratch);
    channelData=single(channelData);
    save(fullfile(dest,sprintf('frame_%05d.mat',k)),'channelData','t','apt','-v7');
    clear channelData
end
