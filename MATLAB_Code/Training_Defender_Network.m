%% Training_Defender_Network.m
% Fixed train/validation/test defender training for Reviewer Comment II

clear; clc; close all;

fprintf('\n=== TRAINING DEFENDER NETWORK WITH FIXED SPLIT ===\n');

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

%% 2. Load data and fixed split
load(dataFile, 'originalImages', 'stage1Images');
load(splitFile, 'trainIdx', 'valIdx', 'testIdx');

numPairs = size(originalImages, 4);

fprintf('Total image pairs : %d\n', numPairs);
fprintf('Training pairs    : %d\n', numel(trainIdx));
fprintf('Validation pairs  : %d\n', numel(valIdx));
fprintf('Testing pairs     : %d\n', numel(testIdx));

%% 3. Prepare cover-stego data

% Labels:
% cover = original image
% stego = Stage-1 stego image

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

fprintf('\nTraining samples   : %d\n', numel(trainLabels));
fprintf('Validation samples : %d\n', numel(valLabels));
fprintf('Testing samples    : %d\n', numel(testLabels));

%% 4. Ensure grayscale input size

inputSize = size(originalImages(:,:,:,1));

if numel(inputSize) == 2
    inputSize = [inputSize 1];
end

fprintf('\nInput image size: [%d %d %d]\n', inputSize(1), inputSize(2), inputSize(3));

%% 5. Define defender network

defenderLayers = [
    imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')

    convolution2dLayer(3, 8, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
    dropoutLayer(0.2, 'Name', 'drop1')

    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    dropoutLayer(0.3, 'Name', 'drop2')

    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    averagePooling2dLayer([8 8], 'Name', 'avgpool')

    fullyConnectedLayer(64, 'Name', 'fc1')
    reluLayer('Name', 'relu_fc')
    dropoutLayer(0.5, 'Name', 'drop_fc')

    fullyConnectedLayer(2, 'Name', 'fc_output')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput')
];

fprintf('\nDefender network created.\n');

%% 6. Training options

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

%% 7. Train defender

fprintf('\nTraining defender network...\n');

[defenderNet, trainInfo] = trainNetwork(trainImages, trainLabels, defenderLayers, options);

fprintf('\nTraining complete.\n');

%% 8. Evaluate on training, validation, and independent test sets

fprintf('\n=== FINAL DEFENDER EVALUATION ===\n');

[trainPred, trainScores] = classify(defenderNet, trainImages);
[valPred, valScores]     = classify(defenderNet, valImages);
[testPred, testScores]   = classify(defenderNet, testImages);

trainAcc = mean(trainPred == trainLabels);
valAcc   = mean(valPred == valLabels);
testAcc  = mean(testPred == testLabels);

fprintf('Training Accuracy   : %.4f\n', trainAcc);
fprintf('Validation Accuracy : %.4f\n', valAcc);
fprintf('Test Accuracy       : %.4f\n', testAcc);

%% 9. Compute independent test AUC

classNames = defenderNet.Layers(end).Classes;

stegoClassIndex = find(classNames == "stego");

if isempty(stegoClassIndex)
    error('Class "stego" not found in trained defender.');
end

testStegoScores = testScores(:, stegoClassIndex);

testBinaryLabels = double(testLabels == "stego");

[Xroc, Yroc, Troc, testAUC] = perfcurve(testBinaryLabels, testStegoScores, 1);

fprintf('Test AUC            : %.4f\n', testAUC);

%% 10. Confusion matrix

figure;
confusionchart(testLabels, testPred);
title('Independent Test Confusion Matrix - Defender Network');

%% 11. ROC curve

figure;
plot(Xroc, Yroc, 'LineWidth', 2);
grid on;
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(sprintf('Independent Test ROC Curve - Defender Network (AUC = %.4f)', testAUC));

%% 12. Save final results

outputFile = fullfile(dataRoot, 'defender_fixed_split_results.mat');

save(outputFile, ...
    'defenderNet', ...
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

fprintf('\nSaved defender results to:\n%s\n', outputFile);

fprintf('\n=== DEFENDER TRAINING AND TESTING COMPLETE ===\n');