% SECTION_1_SETUP_AND_DATA_PREPARATION

%% ============================================
%% SECTION 1: SETUP, DATA & NETWORK INITIALIZATION
%% ============================================
clear; clc; close all;
fprintf('=== ADD-STEGO STAGE 2: ADVERSARIAL TRAINING SETUP ===\n');

% 1.1 PATHS AND CONFIGURATION
dataRoot = 'E:\RESEARCH\MISCD_V2\FEARE\TVC-FEARE_V1\JOURNAL REVIEW\STEGO IMAGE PROCESSING';
stage1StegoDir = fullfile(dataRoot, 'Stego');
originalImageDir = dataRoot;

% Configuration - ADJUST THESE BASED ON YOUR IMAGES
config.imageSize = [256, 256, 1];  % [height, width, channels]
config.batchSize = 4;              % Start small to test
config.numEpochs = 10;             % Reduced for testing
config.learnRate = 0.001;
config.alpha = 0.7;                % Detector loss weight
config.beta = 0.3;                 % Quality loss weight
config.psnrTarget = 30;            % Minimum acceptable PSNR

fprintf('Configuration:\n');
fprintf('  Image Size: %dx%dx%d\n', config.imageSize(1), config.imageSize(2), config.imageSize(3));
fprintf('  Batch Size: %d\n', config.batchSize);
fprintf('  Epochs: %d\n', config.numEpochs);
fprintf('  Learning Rate: %.4f\n', config.learnRate);

% 1.2 CREATE SYNTHETIC TRAINING DATA (For Initial Testing)
% Since you might not have all data structures ready, let's create synthetic data
fprintf('\nCreating synthetic training data for testing...\n');

% Create dummy Stage1 stego images (I_stage1)
% Simulating your Mod32_2x2 stego images (~29 dB PSNR noise)
numTrainImages = 32;  % Small set for testing
stage1Images = zeros([config.imageSize, numTrainImages], 'single');
originalImages = zeros([config.imageSize, numTrainImages], 'single');

for i = 1:numTrainImages
    % Create a synthetic "original" image (gradient + texture)
    [X, Y] = meshgrid(linspace(0, 1, config.imageSize(2)), ...
                      linspace(0, 1, config.imageSize(1)));
    baseImage = 0.5 + 0.3 * sin(2*pi*X*2) .* cos(2*pi*Y*2) + 0.2 * randn(config.imageSize(1:2));
    originalImages(:,:,:,i) = max(min(baseImage, 1), 0);  % Clip to [0, 1]
    
    % Create synthetic "stego" image by adding noise (simulating ~29 dB PSNR)
    noiseLevel = 0.035;  % Adjust to get ~29 dB PSNR
    noise = noiseLevel * randn(config.imageSize);
    stage1Images(:,:,:,i) = max(min(originalImages(:,:,:,i) + noise, 1), 0);
    
    % Verify PSNR is in your target range
    if i == 1
        testPSNR = psnr(stage1Images(:,:,:,i), originalImages(:,:,:,i));
        fprintf('  Sample synthetic image PSNR: %.2f dB\n', testPSNR);
    end
end

fprintf('Created %d synthetic image pairs for training.\n', numTrainImages);

% 1.3 CREATE DATASET FOR TRAINING
% Create array datastores
dsStage1 = arrayDatastore(stage1Images, 'IterationDimension', 4);
dsOriginal = arrayDatastore(originalImages, 'IterationDimension', 4);

% Combine into a single datastore that yields pairs [I_stage1, I_original]
trainingData = combine(dsStage1, dsOriginal);

% Shuffle the data
trainingData = shuffle(trainingData);

fprintf('Training datastore created and shuffled.\n');