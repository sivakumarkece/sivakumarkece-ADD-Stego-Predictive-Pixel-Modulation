%% ============================================
%% SECTION 3: ADVERSARIAL TRAINING LOOP - CORRECTED
%% ============================================
fprintf('\n=== STARTING ADVERSARIAL TRAINING ===\n');

% 3.1 INITIALIZE TRAINING VARIABLES
averageGrad = [];      % For Adam optimizer state
averageSqGrad = [];    % For Adam optimizer state

% Initialize arrays to track progress
lossHistory = [];
psnrHistory = [];
batchPSNRHistory = [];  % Track PSNR per batch

% Get the total number of training images from the datastore
% Convert combined datastore to tall array to count
dataInfo = preview(trainingData);
numTrainImages = size(dataInfo{1}, 4);

% Calculate number of iterations per epoch
iterationsPerEpoch = floor(numTrainImages / config.batchSize);

if iterationsPerEpoch == 0
    fprintf('WARNING: Batch size (%d) larger than dataset size (%d).\n', ...
            config.batchSize, numTrainImages);
    fprintf('Setting iterationsPerEpoch to 1.\n');
    iterationsPerEpoch = 1;
    config.batchSize = min(config.batchSize, numTrainImages);
end

fprintf('Training on %d images, %d iterations per epoch.\n', ...
        numTrainImages, iterationsPerEpoch);

% 3.2 MAIN TRAINING LOOP
for epoch = 1:config.numEpochs
    fprintf('\n--- Epoch %d/%d ---\n', epoch, config.numEpochs);
    epochLoss = 0;
    epochPSNR = 0;
    
    % Reset datastore for this epoch
    reset(trainingData);
    
    % Track batch progress
    fprintf('Batch Progress: ');
    
    % Batch iteration
    for batchIdx = 1:iterationsPerEpoch
        try
            % Read a batch of data
            batchData = read(trainingData);
            batchStage1 = batchData{1};
            batchOriginal = batchData{2};
            
            % Ensure we have valid data
            if isempty(batchStage1) || isempty(batchOriginal)
                fprintf('\nWarning: Empty batch at iteration %d\n', batchIdx);
                continue;
            end
            
            % Handle variable batch sizes (last batch might be smaller)
            actualBatchSize = size(batchStage1, 4);
            if actualBatchSize < config.batchSize
                % Pad the batch if needed (or just use as-is)
                fprintf('\nNote: Last batch has %d images (expected %d)\n', ...
                        actualBatchSize, config.batchSize);
            end
            
            % Convert to dlarray for automatic differentiation
            dlStage1 = dlarray(single(batchStage1), 'SSCB');
            dlOriginal = dlarray(single(batchOriginal), 'SSCB');
            
            % Evaluate gradients and compute loss
            [loss, gradients, dlStage2] = dlfeval(@modelGradients, ...
                attackerNet, defenderNet, dlStage1, dlOriginal, config.alpha, config.beta);
            
            % Update attacker network using Adam optimizer
            [attackerNet.Learnables, averageGrad, averageSqGrad] = ...
                adamupdate(attackerNet.Learnables, gradients, ...
                          averageGrad, averageSqGrad, batchIdx, config.learnRate);
            
            % Extract loss value for tracking
            currentLoss = extractdata(loss);
            epochLoss = epochLoss + currentLoss;
            
            % Calculate PSNR for this batch
            currentPSNR = mean(psnr(extractdata(dlStage2), extractdata(dlOriginal)));
            epochPSNR = epochPSNR + currentPSNR;
            batchPSNRHistory = [batchPSNRHistory; currentPSNR]; %#ok<AGROW>
            
            % Display progress dots
            if mod(batchIdx, 2) == 0
                fprintf('.');
            end
            
            % Display detailed progress every 4 batches
            if mod(batchIdx, 4) == 0
                fprintf(' [Batch %d: Loss=%.3f, PSNR=%.1fdB]', ...
                        batchIdx, currentLoss, currentPSNR);
            end
            
        catch ME
            fprintf('\nERROR in batch %d: %s\n', batchIdx, ME.message);
            fprintf('Skipping this batch and continuing...\n');
            continue;
        end
    end
    
    % Calculate epoch averages
    avgEpochLoss = epochLoss / iterationsPerEpoch;
    avgEpochPSNR = epochPSNR / iterationsPerEpoch;
    
    % Record epoch metrics
    lossHistory = [lossHistory; avgEpochLoss]; %#ok<AGROW>
    psnrHistory = [psnrHistory; avgEpochPSNR]; %#ok<AGROW>
    
    % Display epoch summary
    fprintf('\nEpoch %d Summary:\n', epoch);
    fprintf('  Average Loss:     %.4f\n', avgEpochLoss);
    fprintf('  Average PSNR:     %.2f dB\n', avgEpochPSNR);
    fprintf('  Perturbation norm: %.6f\n', ...
            mean(extractdata(abs(forward(attackerNet, dlStage1))), 'all'));
    
    % Optional: Save checkpoint every 2 epochs for testing
    if mod(epoch, 2) == 0
        checkpointPath = fullfile(dataRoot, sprintf('checkpoint_epoch_%d.mat', epoch));
        save(checkpointPath, 'attackerNet', 'lossHistory', 'psnrHistory', 'config');
        fprintf('  Checkpoint saved to: %s\n', checkpointPath);
    end
end

fprintf('\n=== TRAINING COMPLETE ===\n');

% 3.3 GRADIENT COMPUTATION FUNCTION (CORRECTED)
function [totalLoss, gradients, dlStage2] = modelGradients(...
    attackerNet, defenderNet, dlStage1, dlOriginal, alpha, beta)
    
    % 1. Generate perturbation
    delta = forward(attackerNet, dlStage1);
    
    % 2. Create adversarial image (I_stage2)
    dlStage2 = dlStage1 + delta;
    dlStage2 = max(min(dlStage2, 1), 0);  % Clip to valid range [0, 1]
    
    % 3. Pass through defender network
    defenderScores = forward(defenderNet, dlStage2);
    
    % 4. Compute losses
    batchSize = size(dlStage1, 4);
    
    % Detector loss: Cross-entropy
    % defenderScores should be [2, batchSize]
    % Target: we want "cover" class (class 1 in 1-based indexing)
    
    % Create one-hot encoded targets for "cover" class
    % Class 1 = cover, Class 2 = stego
    targets = zeros(2, batchSize, 'single');
    targets(1, :) = 1;  % Set first row (cover class) to 1
    
    % Calculate cross-entropy loss
    detectorLoss = crossentropy(defenderScores, targets, 'DataFormat', 'CB');
    
    % Quality loss: Mean Squared Error
    qualityLoss = mse(dlStage2, dlOriginal);
    
    % Combined loss
    totalLoss = alpha * detectorLoss + beta * qualityLoss;
    
    % 5. Compute gradients (only for attacker network)
    gradients = dlgradient(totalLoss, attackerNet.Learnables);
end

% 3.4 DISPLAY FINAL TRAINING STATISTICS
fprintf('\n=== FINAL TRAINING STATISTICS ===\n');
fprintf('Total epochs trained: %d\n', config.numEpochs);
fprintf('Final average loss: %.4f\n', lossHistory(end));
fprintf('Final average PSNR: %.2f dB\n', psnrHistory(end));

% Calculate overall improvement
if length(psnrHistory) > 1
    initialPSNR = psnrHistory(1);
    finalPSNR = psnrHistory(end);
    improvement = finalPSNR - initialPSNR;
    fprintf('PSNR improvement from epoch 1 to %d: %.2f dB\n', ...
            config.numEpochs, improvement);
end

% Display loss trend
fprintf('\nLoss trend (first 5 vs last 5 epochs):\n');
if length(lossHistory) >= 10
    fprintf('First 5 epochs:  %.4f → %.4f → %.4f → %.4f → %.4f\n', ...
            lossHistory(1:5));
    fprintf('Last 5 epochs:   %.4f → %.4f → %.4f → %.4f → %.4f\n', ...
            lossHistory(end-4:end));
else
    fprintf('Loss history: ');
    fprintf('%.4f ', lossHistory);
    fprintf('\n');
end