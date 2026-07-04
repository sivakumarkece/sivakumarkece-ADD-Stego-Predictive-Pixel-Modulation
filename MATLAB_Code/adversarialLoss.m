function [totalLoss, detectorLoss, qualityLoss] = adversarialLoss(I_stage2, I_original, defenderPredictions)
    % Calculates the combined loss for the attacker network.
    % defenderPredictions: The class scores (logits) from the steganalysis defender.
    
    % 1. Detector Loss (Cross-Entropy): Fool the defender.
    % Target label is 0 ("cover") for the adversarial stego image.
    targetLabels = zeros(size(defenderPredictions, 1), 1, 'single'); % Label 0
    detectorLoss = crossentropy(defenderPredictions, targetLabels);
    
    % 2. Quality Loss (MSE): Preserve visual fidelity to the original cover.
    qualityLoss = mse(I_stage2, I_original);
    
    % 3. Combine Losses
    alpha = 0.7; % Weight for detector loss
    beta = 0.3;  % Weight for quality loss
    totalLoss = alpha * detectorLoss + beta * qualityLoss;
end