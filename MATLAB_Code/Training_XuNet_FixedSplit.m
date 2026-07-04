%% Training_XuNet_FixedSplit.m
% Xu-Net style steganalyzer using fixed train/validation/test split
% Reviewer Comment II: independent test evaluation

clear;
clc;
close all;

fprintf('\n=== TRAINING Xu-Net WITH FIXED SPLIT ===\n');

%% 1. Paths
dataRoot  = 'E:\RESEARCH\STEGO IMAGE PROCESSING';
dataFile  = fullfile(dataRoot, 'real_stage1_data.mat');
splitFile = fullfile(dataRoot, 'steganalysis_fixed_split.mat');

if ~exist(dataFile, 'file')
    error('real_stage1_data.mat not found.');
end

if ~exist(splitFile, 'file')
    error('steganalysis_fixed_split.mat not found. Run SECTION_2_FIXED_DATASET_SPLIT.m first.');
end

%% 2. Load data
load(dataFile, 'originalImages', 'stage1Images');
load(splitFile, 'trainIdx', 'valIdx', 'testIdx');

%% 3. Force image arrays to H x W x C x N format
originalImages = force4D(originalImages);
stage1Images   = force4D(stage1Images);

numPairs = size(originalImages, 4);

fprintf('Total image pairs : %d\n', numPairs);
fprintf('Training pairs    : %d\n', numel(trainIdx));
fprintf('Validation pairs  : %d\n', numel(valIdx));
fprintf('Testing pairs     : %d\n', numel(testIdx));

%% 4. Prepare fixed split data
trainImages = cat(4, originalImages(:,:,:,trainIdx), stage1Images(:,:,:,trainIdx));
trainLabels = categorical([ ...
    repmat("cover", numel(trainIdx), 1); ...
    repmat("stego", numel(trainIdx), 1)]);

valImages = cat(4, originalImages(:,:,:,valIdx), stage1Images(:,:,:,valIdx));
valLabels = categorical([ ...
    repmat("cover", numel(valIdx), 1); ...
    repmat("stego", numel(valIdx), 1)]);

testImages = cat(4, originalImages(:,:,:,testIdx), stage1Images(:,:,:,testIdx));
testLabels = categorical([ ...
    repmat("cover", numel(testIdx), 1); ...
    repmat("stego", numel(testIdx), 1)]);

trainImages = single(trainImages);
valImages   = single(valImages);
testImages  = single(testImages);

inputSize = [size(trainImages,1), size(trainImages,2), size(trainImages,3)];

fprintf('\nInput image size: [%d %d %d]\n', inputSize(1), inputSize(2), inputSize(3));

%% 5. Fixed high-pass filter initialization
hpfKernel = single([ ...
    -1   2  -2   2  -1; ...
     2  -6   8  -6   2; ...
    -2   8 -12   8  -2; ...
     2  -6   8  -6   2; ...
    -1   2  -2   2  -1] / 12);

numHPFFilters = 8;

hpfWeights = zeros(5,5,inputSize(3),numHPFFilters,'single');

for c = 1:inputSize(3)
    for f = 1:numHPFFilters
        hpfWeights(:,:,c,f) = hpfKernel;
    end
end

hpfBias = zeros(1,numHPFFilters,'single');

%% 6. Define Xu-Net style CNN
layers = [
    imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')

    convolution2dLayer(5, numHPFFilters, ...
        'Padding', 'same', ...
        'Name', 'hpf_conv', ...
        'Weights', hpfWeights, ...
        'Bias', hpfBias, ...
        'WeightLearnRateFactor', 0, ...
        'BiasLearnRateFactor', 0)

    reluLayer('Name', 'hpf_relu')

    convolution2dLayer(3, 8, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    tanhLayer('Name', 'tanh1')
    averagePooling2dLayer(5, 'Stride', 2, 'Padding', 'same', 'Name', 'avgpool1')

    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    tanhLayer('Name', 'tanh2')
    averagePooling2dLayer(5, 'Stride', 2, 'Padding', 'same', 'Name', 'avgpool2')

    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    averagePooling2dLayer(5, 'Stride', 2, 'Padding', 'same', 'Name', 'avgpool3')

    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    reluLayer('Name', 'relu4')
    averagePooling2dLayer(5, 'Stride', 2, 'Padding', 'same', 'Name', 'avgpool4')

    convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv5')
    batchNormalizationLayer('Name', 'bn5')
    reluLayer('Name', 'relu5')

    globalAveragePooling2dLayer('Name', 'gap')

    fullyConnectedLayer(2, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput')
];

fprintf('\nXu-Net style network created successfully.\n');

%% 7. Training options
options = trainingOptions('adam', ...
    'MaxEpochs', 80, ...
    'MiniBatchSize', 8, ...
    'InitialLearnRate', 0.0005, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 20, ...
    'L2Regularization', 0.001, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {valImages, valLabels}, ...
    'ValidationFrequency', 10, ...
    'Plots', 'training-progress', ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'auto');

%% 8. Train Xu-Net
fprintf('\nTraining Xu-Net style steganalyzer...\n');

[XuNet, trainInfo] = trainNetwork(trainImages, trainLabels, layers, options);

fprintf('\nTraining complete.\n');

%% 9. Evaluate
fprintf('\n=== FINAL Xu-Net EVALUATION ===\n');

[trainPred, trainScores] = classify(XuNet, trainImages);
[valPred, valScores]     = classify(XuNet, valImages);
[testPred, testScores]   = classify(XuNet, testImages);

trainAcc = mean(trainPred == trainLabels);
valAcc   = mean(valPred == valLabels);
testAcc  = mean(testPred == testLabels);

fprintf('Training Accuracy   : %.4f\n', trainAcc);
fprintf('Validation Accuracy : %.4f\n', valAcc);
fprintf('Test Accuracy       : %.4f\n', testAcc);

%% 10. Test AUC
classNames = XuNet.Layers(end).Classes;
stegoClassIndex = find(classNames == "stego");

if isempty(stegoClassIndex)
    error('Class "stego" not found.');
end

testStegoScores = testScores(:, stegoClassIndex);
testBinaryLabels = double(testLabels == "stego");

[Xroc, Yroc, Troc, testAUC] = perfcurve(testBinaryLabels, testStegoScores, 1);

fprintf('Test AUC            : %.4f\n', testAUC);

%% 11. Confusion matrix
figure;
confusionchart(testLabels, testPred);
title('Independent Test Confusion Matrix - Xu-Net');

%% 12. ROC curve
figure;
plot(Xroc, Yroc, 'LineWidth', 2);
grid on;
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(sprintf('Independent Test ROC Curve - Xu-Net (AUC = %.4f)', testAUC));

%% 13. Save results
outputFile = fullfile(dataRoot, 'xunet_fixed_split_results.mat');

save(outputFile, ...
    'XuNet', ...
    'trainInfo', ...
    'trainIdx', ...
    'valIdx', ...
    'testIdx', ...
    'trainAcc', ...
    'valAcc', ...
    'testAcc', ...
    'testAUC', ...
    'testPred', ...
    'testLabels', ...
    'testScores', ...
    'Xroc', ...
    'Yroc', ...
    'Troc', ...
    '-v7.3');

fprintf('\nSaved Xu-Net results to:\n%s\n', outputFile);

fprintf('\n=== Xu-Net FIXED-SPLIT TRAINING COMPLETE ===\n');

%% ========================================================================
% Local helper function
%% ========================================================================
function X = force4D(X)

    if ndims(X) == 3
        X = reshape(X, size(X,1), size(X,2), 1, size(X,3));
    elseif ndims(X) == 4
        % already in H x W x C x N format
    else
        error('Unsupported image array dimension.');
    end

end