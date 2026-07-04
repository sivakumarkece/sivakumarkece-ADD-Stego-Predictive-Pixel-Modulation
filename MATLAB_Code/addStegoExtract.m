function [I_recovered, secretBits] = addStegoExtract(I_stego, config, innParams, adjustmentMap)
    % Remove security adjustments
    I_after_adj = I_stego - adjustmentMap;
    I_after_adj = max(min(I_after_adj, 1), 0);
    
    % ACTUAL extraction from adaptive core
    [I_recovered, secretDigits] = actualExtractFromAdaptiveCore(I_after_adj, config);
    
    % Convert digits back to bits
    if config.embeddedDigits > 0
        secretBits = convertDigitsToBits(secretDigits, config.modulusHigh, config.embeddedDigits);
    else
        secretBits = [];  # No bits were embedded
    end
end

function [I_recovered, secretDigits] = actualExtractFromAdaptiveCore(I, config)
    % Reverse the embedding process
    [M, N] = size(I);
    I_recovered = I;
    secretDigits = [];
    
    blockSize = config.baseBlockSize;
    
    for i = 1:blockSize:M-blockSize+1
        for j = 1:blockSize:N-blockSize+1
            block = I(i:i+blockSize-1, j:j+blockSize-1);
            sigma = std(block(:));
            
            % Use same classification as embedding
            if sigma <= 3
                currentDelta = config.modulusHigh;
                usePVO_k = 2;
            elseif sigma <= 8
                currentDelta = config.modulusMed;
                usePVO_k = 1;
            else
                currentDelta = config.modulusLow;
                usePVO_k = 1;
            end
            
            % Extract from first few pixels
            for k = 1:usePVO_k
                if k == 1
                    row = 1; col = 1;
                elseif k == 2
                    row = 1; col = 2;
                end
                
                pixelVal = block(row, col);
                
                % Same predictor as in embedding
                predVal = 0.5;
                if row > 1 && col > 1
                    predVal = (block(row-1, col) + block(row, col-1)) / 2;
                elseif row > 1
                    predVal = block(row-1, col);
                elseif col > 1
                    predVal = block(row, col-1);
                end
                
                % Extract digit
                e_prime = (pixelVal - predVal) * 256;  # Reverse scaling
                s = mod(round(e_prime), currentDelta);
                secretDigits = [secretDigits, s];
                
                # Recover original pixel
                r = mod(round(e_prime), currentDelta);
                d = floor(e_prime / currentDelta);
                
                if r >= s
                    e = d * currentDelta + r;
                else
                    e = (d - 1) * currentDelta + r;
                end
                
                originalPixel = predVal + e / 256;
                I_recovered(i+row-1, j+col-1) = originalPixel;
            end
        end
    end
end