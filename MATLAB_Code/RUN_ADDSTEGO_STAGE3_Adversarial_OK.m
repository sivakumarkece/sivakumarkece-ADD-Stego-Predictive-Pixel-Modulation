function RUN_ADDSTEGO_STAGE3_RegimeA_STRONGD()
% =====================================================================
% ADD-Stego Stage-3: Adversarial Steganalytic Training (Regime-A ONLY)
% STRONG + FAST Steganalyzer D + AUC + Paper-ready security plots (ROC/Curves)
% =====================================================================
% FIXES IN THIS FINAL VERSION (what was failing before is now enforced):
%   (1) BCE target tensor is constructed to MATCH logits size (no dim-label mismatch)
%   (2) ROC/AUC uses a consistent "positive = stego" definition
%   (3) If AUC<0.5 due to score polarity, scores are auto-flipped for plotting/reporting
%   (4) TV loss uses robust cropping to avoid 256/255 mismatch
%   (5) All dlarray ops avoid labeled-matrix multiply issues (no W*X with labels)
%
% Outputs (outDir):
%   - stage3_log.csv
%   - plots/SecurityCurves.png
%   - plots/QualityCurves.png
%   - plots/ROC_Stage1.png
%   - plots/ROC_Stage3.png
%   - samples/epXXX_YY.png  (4-panel montage)
% =====================================================================

clc; close all;

%% -----------------------------
% USER SETTINGS (EDIT THESE)
%% -----------------------------
coverDir = 'E:\RESEARCH\MISCD_V2\FEARE\TVC-FEARE_V1\JOURNAL REVIEW\STEGO IMAGE PROCESSING';
stegoDir = 'E:\RESEARCH\MISCD_V2\FEARE\TVC-FEARE_V1\JOURNAL REVIEW\STEGO IMAGE PROCESSING\Stego';

modTag    = 'Mod16_2x2';       % 'Mod8_2x2' | 'Mod16_2x2' | 'Mod32_2x2'
modeRGB   = false;             % false=grayscale recommended
patchSize = 256;               % 256 fast; 512 more accurate (slower)
miniBatch = 16;                % increase if GPU memory allows

% Training schedule
epochsDpre = 40;
epochsAdv  = 60;

% Optim
lrD = 2e-4;
lrG = 1e-4;
beta1 = 0.5;
beta2 = 0.999;

dSteps = 2;                    % keep D strong
gSteps = 1;

% Imperceptibility
epsResidual = 2/255;           % residual clamp

% Loss weights for G
lambda_adv = 1.0;
lambda_is  = 2.0;
lambda_cov = 0.5;
lambda_tv  = 0.05;

% Output
outRoot = fullfile(stegoDir, 'STAGE3_ADVERSARIAL_RUNS');
runName = sprintf('RUN_STRONGD_%s_%s', modTag, datestr(now,'yyyymmdd_HHMMSS'));
outDir  = fullfile(outRoot, runName);
saveEveryEpoch = 5;
saveSamplesEveryEpoch = 5;

%% -----------------------------
% PREP
%% -----------------------------
mustBeFolder(coverDir);
mustBeFolder(stegoDir);
ensureDir(outDir);
ensureDir(fullfile(outDir,'ckpt'));
ensureDir(fullfile(outDir,'samples'));
ensureDir(fullfile(outDir,'plots'));

useGPU = canUseGPU();
fprintf('[INFO] GPU Available: %d\n', useGPU);

pairs = buildPairs_ModTag(coverDir, stegoDir, modTag);
N = size(pairs,1);
assert(N>0, 'No cover-stego pairs found. Check folders/modTag.');

rng(42);
perm = randperm(N);

% validation size for more stable AUC
nVal = max(8, round(0.2*N));
nTrain = N - nVal;
tr = perm(1:nTrain);
va = perm(nTrain+1:end);

pairsTr = pairs(tr,:);
pairsVa = pairs(va,:);

fprintf('[INFO] Pairs: %d | Train: %d | Val: %d | modTag=%s\n', N, size(pairsTr,1), size(pairsVa,1), modTag);

inCh = ternary(modeRGB, 3, 1);
inputSize = [patchSize patchSize inCh];

% Networks
G = dlnetwork(buildRefinerTiny_FIXED(inputSize));
D = dlnetwork(buildSteganalyzer_STRONG_FIXED(inputSize));

if useGPU
    G = dlupdate(@gpuArray, G);
    D = dlupdate(@gpuArray, D);
end

avgD = []; avgSqD = [];
avgG = []; avgSqG = [];

logFile = fullfile(outDir,'stage3_log.csv');
fid = fopen(logFile,'w');
fprintf(fid,'epoch,phase,lossD,lossG,accS1,aucS1,accS2,aucS2,psnrS2,ssimS2\n');
fclose(fid);

%% =====================================================================
% PHASE-1: PRETRAIN D (cover vs stage-1 stego)
%% =====================================================================
fprintf('\n[REGIME-A] Phase-1: Pretrain STRONG D (%d epochs)\n', epochsDpre);

for ep = 1:epochsDpre
    pairsTr = pairsTr(randperm(size(pairsTr,1)),:);
    lossD_list = [];

    for i = 1:miniBatch:size(pairsTr,1)
        idx = i:min(i+miniBatch-1, size(pairsTr,1));
        [dlI, dlIs] = loadBatch(pairsTr(idx,:), patchSize, modeRGB, useGPU);

        [lossD, gradsD] = dlfeval(@gradientsD_pretrain, D, dlI, dlIs);
        [D, avgD, avgSqD] = adamupdate(D, gradsD, avgD, avgSqD, ep, lrD, beta1, beta2);

        lossD_list(end+1) = double(gather(extractdata(lossD))); %#ok<AGROW>
    end

    % Metrics on validation (Stage-1 only)
    mS1 = evalD_metrics(D, [], pairsVa, patchSize, modeRGB, useGPU, false, epsResidual);

    fprintf('[D-pre] ep=%03d lossD=%.4f | accS1=%.3f aucS1=%.3f\n', ep, mean(lossD_list), mS1.acc, mS1.auc);
    appendLog(logFile, ep, 'preD', mean(lossD_list), NaN, mS1.acc, mS1.auc, NaN, NaN, NaN, NaN);

    if mod(ep,saveEveryEpoch)==0
        save(fullfile(outDir,'ckpt',sprintf('preD_ep%03d.mat',ep)),'D','G','ep','-v7.3');
    end
end

%% =====================================================================
% PHASE-2: ADVERSARIAL TRAINING
%% =====================================================================
fprintf('\n[REGIME-A] Phase-2: Adversarial train G (%d epochs)\n', epochsAdv);

for ep = 1:epochsAdv
    pairsTr = pairsTr(randperm(size(pairsTr,1)),:);

    lossD_list = [];
    lossG_list = [];

    for i = 1:miniBatch:size(pairsTr,1)
        idx = i:min(i+miniBatch-1, size(pairsTr,1));
        [dlI, dlIs] = loadBatch(pairsTr(idx,:), patchSize, modeRGB, useGPU);

        % --- D steps (cover vs refined)
        for k = 1:dSteps
            [lossD, gradsD] = dlfeval(@gradientsD_adv, D, G, dlI, dlIs, epsResidual);
            [D, avgD, avgSqD] = adamupdate(D, gradsD, avgD, avgSqD, ep, lrD, beta1, beta2);
            lossD_list(end+1) = double(gather(extractdata(lossD))); %#ok<AGROW>
        end

        % --- G steps (fool D + quality constraints)
        for k = 1:gSteps
            [lossG, gradsG] = dlfeval(@gradientsG_adv, G, D, dlI, dlIs, ...
                epsResidual, lambda_adv, lambda_is, lambda_cov, lambda_tv);
            [G, avgG, avgSqG] = adamupdate(G, gradsG, avgG, avgSqG, ep, lrG, beta1, beta2);
            lossG_list(end+1) = double(gather(extractdata(lossG))); %#ok<AGROW>
        end
    end

    % Validation metrics
    mS1 = evalD_metrics(D, [], pairsVa, patchSize, modeRGB, useGPU, false, epsResidual); % cover vs stage-1
    mS2 = evalD_metrics(D, G,  pairsVa, patchSize, modeRGB, useGPU, true,  epsResidual); % cover vs refined

    fprintf('[ADV] ep=%03d lossD=%.4f lossG=%.4f | accS1=%.3f aucS1=%.3f | accS2=%.3f aucS2=%.3f | PSNR=%.2f SSIM=%.4f\n', ...
        ep, mean(lossD_list), mean(lossG_list), mS1.acc, mS1.auc, mS2.acc, mS2.auc, mS2.psnr, mS2.ssim);

    appendLog(logFile, ep, 'adv', mean(lossD_list), mean(lossG_list), ...
        mS1.acc, mS1.auc, mS2.acc, mS2.auc, mS2.psnr, mS2.ssim);

    if mod(ep,saveEveryEpoch)==0
        save(fullfile(outDir,'ckpt',sprintf('adv_ep%03d.mat',ep)),'D','G','ep','-v7.3');
    end
    if mod(ep,saveSamplesEveryEpoch)==0
        saveSamples(G, pairsVa, patchSize, modeRGB, useGPU, outDir, ep, epsResidual);
    end
end

%% =====================================================================
% FINAL: PLOTS FOR PAPER + ROC
%% =====================================================================
makePaperPlots(logFile, outDir);

rocStage1 = evalROC_points(D, [], pairsVa, patchSize, modeRGB, useGPU, false, epsResidual);
rocStage3 = evalROC_points(D, G,  pairsVa, patchSize, modeRGB, useGPU, true,  epsResidual);

plotROC(rocStage1, fullfile(outDir,'plots','ROC_Stage1.png'), 'ROC: Cover vs Stage-1 Stego (Is)');
plotROC(rocStage3, fullfile(outDir,'plots','ROC_Stage3.png'), 'ROC: Cover vs Stage-3 Refined Stego (I'')');

fprintf('\n[DONE] Stage-3 (Regime-A, Strong D) complete.\nOutput: %s\nLog: %s\n', outDir, logFile);

end

%% =====================================================================
% PAIR BUILDER
%% =====================================================================
function pairs = buildPairs_ModTag(coverDir, stegoDir, modTag)
C = dir(fullfile(coverDir,'*.tiff'));
pairs = strings(0,2);
for i = 1:numel(C)
    base = erase(C(i).name,'.tiff');
    stegoName = base + "_" + modTag + "_stego.bmp";
    stegoPath = fullfile(stegoDir, stegoName);
    if exist(stegoPath,'file')
        pairs(end+1,1) = fullfile(coverDir, C(i).name); %#ok<AGROW>
        pairs(end,2)   = stegoPath;
    end
end
pairs = cellstr(pairs);
end

%% =====================================================================
% BATCH LOADER (random paired crops)
%% =====================================================================
function [dlI, dlIs] = loadBatch(pairsBatch, patchSize, modeRGB, useGPU)
B = size(pairsBatch,1);
Ibatch  = [];
Isbatch = [];
for b = 1:B
    I  = im2single(imread(pairsBatch{b,1}));
    Is = im2single(imread(pairsBatch{b,2}));

    if ~modeRGB
        if size(I,3)==3,  I  = rgb2gray(I);  end
        if size(Is,3)==3, Is = rgb2gray(Is); end
    else
        if size(I,3)==1,  I  = repmat(I,[1 1 3]);  end
        if size(Is,3)==1, Is = repmat(Is,[1 1 3]); end
    end

    [I, Is] = randomCropPair(I, Is, patchSize);
    Ibatch  = cat(4, Ibatch,  I);
    Isbatch = cat(4, Isbatch, Is);
end

dlI  = dlarray(Ibatch,  'SSCB');
dlIs = dlarray(Isbatch, 'SSCB');

if useGPU
    dlI  = gpuArray(dlI);
    dlIs = gpuArray(dlIs);
end
end

function [A,B] = randomCropPair(A,B,sz)
[h,w,~] = size(A);
if h < sz || w < sz
    A = imresize(A, [max(sz,h) max(sz,w)]);
    B = imresize(B, [max(sz,h) max(sz,w)]);
    [h,w,~] = size(A);
end
y = randi([1, h - sz + 1]);
x = randi([1, w - sz + 1]);
A = A(y:y+sz-1, x:x+sz-1, :);
B = B(y:y+sz-1, x:x+sz-1, :);
end

%% =====================================================================
% NETWORKS
%% =====================================================================
function lgraph = buildRefinerTiny_FIXED(inputSize)
layers = [
    imageInputLayer(inputSize,'Normalization','none','Name','in')
    convolution2dLayer(3,32,'Padding','same','Name','c1')
    reluLayer('Name','r1')
    convolution2dLayer(3,32,'Padding','same','Name','c2')
    reluLayer('Name','r2')
    convolution2dLayer(1,inputSize(3),'Padding','same','Name','raw')
];
lgraph = layerGraph(layers);
end

function lgraph = buildSteganalyzer_STRONG_FIXED(inputSize)
layers = [
    imageInputLayer(inputSize,'Normalization','none','Name','in')
    functionLayer(@(X)hpfBank8(X),'Name','hpf','Formattable',true)

    convolution2dLayer(3,16,'Padding','same','Name','c1')
    batchNormalizationLayer('Name','bn1')
    leakyReluLayer(0.1,'Name','l1')

    convolution2dLayer(3,16,'Padding','same','Name','c2')
    batchNormalizationLayer('Name','bn2')
    leakyReluLayer(0.1,'Name','l2')
    averagePooling2dLayer(2,'Stride',2,'Name','p1')

    convolution2dLayer(3,32,'Padding','same','Name','c3')
    batchNormalizationLayer('Name','bn3')
    leakyReluLayer(0.1,'Name','l3')

    convolution2dLayer(3,32,'Padding','same','Name','c4')
    batchNormalizationLayer('Name','bn4')
    leakyReluLayer(0.1,'Name','l4')
    averagePooling2dLayer(2,'Stride',2,'Name','p2')

    convolution2dLayer(3,64,'Padding','same','Name','c5')
    batchNormalizationLayer('Name','bn5')
    leakyReluLayer(0.1,'Name','l5')

    convolution2dLayer(3,64,'Padding','same','Name','c6')
    batchNormalizationLayer('Name','bn6')
    leakyReluLayer(0.1,'Name','l6')

    globalAveragePooling2dLayer('Name','gap')
    fullyConnectedLayer(1,'Name','fc')
];
lgraph = layerGraph(layers);
end

function Y = hpfBank8(X)
% X: dlarray SSCB, 1ch or 3ch
% Y: dlarray SSCB, 8ch

x = X;
if size(x,3) == 3
    x = mean(x,3); % grayscale
end

% Use the SAME numeric class/device style as input (important during init)
likeX = extractdata(x);

K = zeros(3,3,1,8,'like',likeX);

K(:,:,:,1) = cast([ 0 -1  0; -1  4 -1;  0 -1  0], 'like', likeX); % Laplacian
K(:,:,:,2) = cast([-1 -1 -1; -1  8 -1; -1 -1 -1], 'like', likeX); % Laplacian-8
K(:,:,:,3) = cast([ 1 -2  1; -2  4 -2;  1 -2  1], 'like', likeX); % 2nd deriv
K(:,:,:,4) = cast([ 0  1  0;  1 -4  1;  0  1  0], 'like', likeX); % inv lap
K(:,:,:,5) = cast([ 1  0 -1;  0  0  0; -1  0  1], 'like', likeX); % diag
K(:,:,:,6) = cast([ 0 -1  0;  0  2  0;  0 -1  0], 'like', likeX); % vertical HP
K(:,:,:,7) = cast([ 0  0  0; -1  2 -1;  0  0  0], 'like', likeX); % horiz HP
K(:,:,:,8) = cast([-1  2 -1;  2 -4  2; -1  2 -1], 'like', likeX); % cross HP

% IMPORTANT: bias must be scalar OR vector length=8 (NOT [])
b = zeros(8,1,'like',likeX);

Y = dlconv(x, K, b, 'Padding','same');
end


%% =====================================================================
% FORWARD G
%% =====================================================================
function [I2, R] = forwardG(G, Is, epsResidual)
Rraw = forward(G, Is);
R = epsResidual .* tanh(Rraw);
I2 = clamp01(Is + R);
end

%% =====================================================================
% LOSSES / GRADIENTS
%% =====================================================================
function [lossD, gradsD] = gradientsD_pretrain(D, I, Is)
% IMPORTANT: logits shape can be 1x1x1x(2B). Build targets with SAME shape.
X = cat(4, I, Is);
B = size(I,4);

logits = forward(D, X);                      % 1x1x1x(2B)
T = zeros(size(logits), 'like', logits);     % cover=0
T(:,:,:,B+1:end) = 1;                        % stego=1

lossD = bceWithLogits(logits, T);
gradsD = dlgradient(lossD, D.Learnables);
end

function [lossD, gradsD] = gradientsD_adv(D, G, I, Is, epsResidual)
[I2,~] = forwardG(G, Is, epsResidual);
X = cat(4, I, I2);
B = size(I,4);

logits = forward(D, X);
T = zeros(size(logits), 'like', logits);
T(:,:,:,B+1:end) = 1;

lossD = bceWithLogits(logits, T);
gradsD = dlgradient(lossD, D.Learnables);
end

function [lossG, gradsG] = gradientsG_adv(G, D, I, Is, epsResidual, lambda_adv, lambda_is, lambda_cov, lambda_tv)
[I2, R] = forwardG(G, Is, epsResidual);

% Make D think refined stego is COVER (target = 0)
logitsFake = forward(D, I2);                 % 1x1x1xB
Tcover = zeros(size(logitsFake), 'like', logitsFake);

Ladv = bceWithLogits(logitsFake, Tcover);
Lis  = mean(abs(I2 - Is), 'all');
Lcov = mean(abs(I2 - I),  'all');
Ltv  = totalVariation(R);

lossG = lambda_adv*Ladv + lambda_is*Lis + lambda_cov*Lcov + lambda_tv*Ltv;
gradsG = dlgradient(lossG, G.Learnables);
end

function y = bceWithLogits(logits, targets)
x = logits; t = targets;
y = mean( max(x,0) - x.*t + log(1 + exp(-abs(x))) , 'all');
end

function tv = totalVariation(R)
dx = R(2:end,:,:,:) - R(1:end-1,:,:,:);
dy = R(:,2:end,:,:) - R(:,1:end-1,:,:);
dx = dx(:,1:end-1,:,:);
dy = dy(1:end-1,:,:,:);
tv = mean(abs(dx),'all') + mean(abs(dy),'all');
end

%% =====================================================================
% METRICS: ACC + AUC + PSNR/SSIM
%% =====================================================================
function out = evalD_metrics(D, G, pairsVa, patchSize, modeRGB, useGPU, useG, epsResidual)
n = size(pairsVa,1);
scores = [];
labels = [];
psnrList = [];
ssimList = [];

for i = 1:n
    [dlI, dlIs] = loadBatch(pairsVa(i,:), patchSize, modeRGB, useGPU);

    if useG
        [dlS,~] = forwardG(G, dlIs, epsResidual);
    else
        dlS = dlIs;
    end

    % probability(stego) = sigmoid(logit)
    pC = gather(extractdata(sigmoid(forward(D, dlI))));
    pS = gather(extractdata(sigmoid(forward(D, dlS))));

    pC = pC(:)';   % enforce row vector
    pS = pS(:)';

    scores = [scores, pC, pS]; %#ok<AGROW>
    labels = [labels, zeros(1,numel(pC)), ones(1,numel(pS))]; %#ok<AGROW>

    if useG
        Icpu = gather(extractdata(dlI));
        Scpu = gather(extractdata(dlS));
        Ic = Icpu(:,:,:,1);
        Ss = Scpu(:,:,:,1);
        psnrList(end+1) = psnr_fallback(Ss, Ic); %#ok<AGROW>
        ssimList(end+1) = ssim_fallback(Ss, Ic); %#ok<AGROW>
    end
end

pred = (scores >= 0.5);
out.acc = mean(pred == labels);

[auc,~,~,~] = aucROC(labels, scores);  % auc is auto-flipped to >=0.5
out.auc = auc;

if isempty(psnrList)
    out.psnr = NaN; out.ssim = NaN;
else
    out.psnr = mean(psnrList);
    out.ssim = mean(ssimList);
end
end

function roc = evalROC_points(D, G, pairsVa, patchSize, modeRGB, useGPU, useG, epsResidual)
n = size(pairsVa,1);
scores = []; labels = [];
for i = 1:n
    [dlI, dlIs] = loadBatch(pairsVa(i,:), patchSize, modeRGB, useGPU);
    if useG
        [dlS,~] = forwardG(G, dlIs, epsResidual);
    else
        dlS = dlIs;
    end
    pC = gather(extractdata(sigmoid(forward(D, dlI)))); pC = pC(:)';
    pS = gather(extractdata(sigmoid(forward(D, dlS)))); pS = pS(:)';

    scores = [scores, pC, pS]; %#ok<AGROW>
    labels = [labels, zeros(1,numel(pC)), ones(1,numel(pS))]; %#ok<AGROW>
end

[auc, fpr, tpr, flipped] = aucROC(labels, scores);

roc.auc = auc;
roc.fpr = fpr;
roc.tpr = tpr;
roc.flipped = flipped; % optional: you can mention in your notes if needed
end

function plotROC(roc, outPng, ttl)
figure('Visible','off'); hold on; grid on;
plot(roc.fpr, roc.tpr, 'LineWidth', 2);
plot([0 1],[0 1],'--','LineWidth',1);
xlabel('False Positive Rate'); ylabel('True Positive Rate');

if isfield(roc,'flipped') && roc.flipped
    title(sprintf('%s | AUC = %.3f (score flipped)', ttl, roc.auc));
else
    title(sprintf('%s | AUC = %.3f', ttl, roc.auc));
end

axis([0 1 0 1]);
set(gca,'FontSize',12);
exportgraphics(gcf,outPng,'Resolution',300);
close(gcf);
end

function [auc, fpr, tpr, flipped] = aucROC(labels, scores)
% labels: 0=cover, 1=stego
% scores: probability(stego)
% We enforce AUC >= 0.5 by flipping score polarity if needed.
labels = labels(:);
scores = scores(:);
flipped = false;

if exist('perfcurve','file') == 2
    [fpr,tpr,~,auc] = perfcurve(labels, scores, 1);
    if auc < 0.5
        flipped = true;
        scores2 = 1 - scores;
        [fpr,tpr,~,auc] = perfcurve(labels, scores2, 1);
    end
    return;
end

% Fallback ROC
[sc, idx] = sort(scores, 'descend');
lb = labels(idx);
P = sum(lb==1); N = sum(lb==0);
tp = cumsum(lb==1);
fp = cumsum(lb==0);
tpr = tp / max(1,P);
fpr = fp / max(1,N);
auc = trapz(fpr, tpr);

if auc < 0.5
    flipped = true;
    scores2 = 1 - scores;
    [sc, idx] = sort(scores2, 'descend');
    lb = labels(idx);
    P = sum(lb==1); N = sum(lb==0);
    tp = cumsum(lb==1);
    fp = cumsum(lb==0);
    tpr = tp / max(1,P);
    fpr = fp / max(1,N);
    auc = trapz(fpr, tpr);
end
end

%% =====================================================================
% SAVE SAMPLE MONTAGES
%% =====================================================================
function saveSamples(G, pairsVa, patchSize, modeRGB, useGPU, outDir, ep, epsResidual)
idx = 1:min(6,size(pairsVa,1));
[dlI, dlIs] = loadBatch(pairsVa(idx,:), patchSize, modeRGB, useGPU);
[dlI2, dlR] = forwardG(G, dlIs, epsResidual);

I  = gather(extractdata(dlI));
Is = gather(extractdata(dlIs));
I2 = gather(extractdata(dlI2));
R  = gather(extractdata(dlR));

for b = 1:size(I,4)
    A = I(:,:,:,b);
    B = Is(:,:,:,b);
    C = I2(:,:,:,b);
    D = abs(R(:,:,:,b)); D = D / max(1e-6, max(D,[],'all'));
    outName = fullfile(outDir,'samples',sprintf('ep%03d_%02d.png',ep,b));
    imwrite(makeMontage4(A,B,C,D), outName);
end
end

function M = makeMontage4(A,B,C,D)
A = toRGB01(A); B = toRGB01(B); C = toRGB01(C); D = toRGB01(D);
M = [A B; C D];
end

function X = toRGB01(X)
X = clamp01(X);
if size(X,3)==1, X = repmat(X,[1 1 3]); end
end

%% =====================================================================
% PAPER-READY PLOTS
%% =====================================================================
function makePaperPlots(logFile, outDir)
T = readtable(logFile);

figure('Visible','off'); tiledlayout(2,1,'Padding','compact','TileSpacing','compact');

idxPre = strcmp(T.phase,'preD');
idxAdv = strcmp(T.phase,'adv');

nexttile; hold on; grid on;
plot(T.epoch(idxPre), T.accS1(idxPre), '-o','LineWidth',1.5);
plot(T.epoch(idxAdv), T.accS1(idxAdv), '-o','LineWidth',1.5);
plot(T.epoch(idxAdv), T.accS2(idxAdv), '-o','LineWidth',1.5);
xlabel('Epoch'); ylabel('Accuracy');
title('Steganalyzer Accuracy (Stage-1 vs Stage-3)');
legend('accS1 (preD)','accS1 (adv)','accS2 (adv)','Location','best');
ylim([0 1]);

nexttile; hold on; grid on;
plot(T.epoch(idxPre), T.aucS1(idxPre), '-o','LineWidth',1.5);
plot(T.epoch(idxAdv), T.aucS1(idxAdv), '-o','LineWidth',1.5);
plot(T.epoch(idxAdv), T.aucS2(idxAdv), '-o','LineWidth',1.5);
xlabel('Epoch'); ylabel('AUC');
title('Steganalyzer ROC-AUC (Stage-1 vs Stage-3)');
legend('aucS1 (preD)','aucS1 (adv)','aucS2 (adv)','Location','best');
ylim([0 1]);

exportgraphics(gcf, fullfile(outDir,'plots','SecurityCurves.png'), 'Resolution', 300);
close(gcf);

figure('Visible','off'); tiledlayout(2,1,'Padding','compact','TileSpacing','compact');

nexttile; hold on; grid on;
plot(T.epoch(idxAdv), T.psnrS2(idxAdv), '-o','LineWidth',1.5);
xlabel('Epoch'); ylabel('PSNR (dB)');
title('Stage-3 Quality (PSNR of refined stego vs cover)');

nexttile; hold on; grid on;
plot(T.epoch(idxAdv), T.ssimS2(idxAdv), '-o','LineWidth',1.5);
xlabel('Epoch'); ylabel('SSIM');
title('Stage-3 Quality (SSIM of refined stego vs cover)');
ylim([0 1]);

exportgraphics(gcf, fullfile(outDir,'plots','QualityCurves.png'), 'Resolution', 300);
close(gcf);
end

%% =====================================================================
% UTILS
%% =====================================================================
function y = sigmoid(x)
y = 1 ./ (1 + exp(-x));
end

function X = clamp01(X)
X = min(max(X,0),1);
end

function v = psnr_fallback(A,B)
mse = mean((A(:)-B(:)).^2);
if mse < 1e-12, v = 99; else, v = 10*log10(1/mse); end
end

function v = ssim_fallback(A,B)
if exist('ssim','file') == 2
    try
        if size(A,3)==3, A = rgb2gray(A); end
        if size(B,3)==3, B = rgb2gray(B); end
        v = ssim(A,B); return;
    catch
    end
end
a = A(:); b = B(:);
a = a - mean(a); b = b - mean(b);
den = (std(a)+1e-6)*(std(b)+1e-6);
v = mean(a.*b)/(den);
v = max(min(v,1),-1);
end

function appendLog(logFile, ep, phase, lossD, lossG, accS1, aucS1, accS2, aucS2, psnrS2, ssimS2)
fid = fopen(logFile,'a');
fprintf(fid,'%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n', ep, phase, ...
    nanfix(lossD), nanfix(lossG), nanfix(accS1), nanfix(aucS1), nanfix(accS2), nanfix(aucS2), nanfix(psnrS2), nanfix(ssimS2));
fclose(fid);
end

function x = nanfix(x)
if isnan(x), x = -1; end
end

function ensureDir(d)
if ~exist(d,'dir'), mkdir(d); end
end

function mustBeFolder(d)
assert(exist(d,'dir')==7, 'Folder not found: %s', d);
end

function tf = canUseGPU()
tf = false;
try
    tf = parallel.gpu.GPUDevice.isAvailable;
catch
end
end

function y = ternary(cond, a, b)
if cond, y = a; else, y = b; end
end
