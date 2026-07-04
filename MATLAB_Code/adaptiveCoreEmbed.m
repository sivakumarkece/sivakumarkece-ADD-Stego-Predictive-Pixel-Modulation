function [I_embedded, LM1, configUsed] = adaptiveCoreEmbed(I, secretBits, config)
    [M, N] = size(I);
    I_embedded = I;
    LM1 = false(M, N);
    
    % Convert secret bits to digits
    [secretDigits, bitsUsed] = convertBitsToDigits(secretBits, config.modulusHigh);
    fprintf('    Converted %d bits to %d base-%d digits\n', bitsUsed, length(secretDigits), config.modulusHigh);
    
    % DEBUG: Display block statistics
    blockSize = config.baseBlockSize;
    smoothBlocks = 0; edgeBlocks = 0; complexBlocks = 0;
    
    digitIdx = 1;
    totalDigits = length(secretDigits);
    totalEmbedded = 0;
    successfulBlocks = 0;
    
    % Process ALL blocks systematically
    for i = 1:blockSize:M-blockSize+1
        for j = 1:blockSize:N-blockSize+1
            block = I(i:i+blockSize-1, j:j+blockSize-1);
            
            % Calculate block complexity
            sigma = std(block(:));
            
            % DECREASE thresholds to include more blocks
            if sigma <= 3  % Changed from config.T1 (5)
                % Smooth block - high capacity
                currentDelta = config.modulusHigh;
                usePVO_k = 2;  % Start with k=2 for testing
                embedFlag = true;
                smoothBlocks = smoothBlocks + 1;
                
            elseif sigma <= 8  % Changed from config.T2 (15)
                % Edge block - medium capacity
                currentDelta = config.modulusMed;
                usePVO_k = 1;  % Minimum k
                embedFlag = true;
                edgeBlocks = edgeBlocks + 1;
                
            else
                % Complex block - try with minimal embedding
                currentDelta = config.modulusLow;
                usePVO_k = 1;  % Try embedding just 1 digit
                embedFlag = true;  % ALWAYS try to embed
                complexBlocks = complexBlocks + 1;
            end
            
            % Try embedding if we have digits left
            if embedFlag && digitIdx <= totalDigits
                % Calculate how many digits we can embed in this block
                maxDigitsThisBlock = min(usePVO_k * 2, totalDigits - digitIdx + 1);
                
                if maxDigitsThisBlock > 0
                    digitsToEmbed = secretDigits(digitIdx:min(digitIdx+maxDigitsThisBlock-1, totalDigits));
                    
                    % Simplified embedding - bypass overflow checks temporarily
                    [newBlock, embeddedHere] = simpleEmbed(block, digitsToEmbed, currentDelta);
                    
                    if embeddedHere > 0
                        I_embedded(i:i+blockSize-1, j:j+blockSize-1) = newBlock;
                        digitIdx = digitIdx + embeddedHere;
                        totalEmbedded = totalEmbedded + embeddedHere;
                        successfulBlocks = successfulBlocks + 1;
                    end
                end
            end
        end
    end
    
    % DEBUG output
    fprintf('    Block statistics: Smooth=%d, Edge=%d, Complex=%d\n', smoothBlocks, edgeBlocks, complexBlocks);
    fprintf('    Successfully embedded %d/%d digits in %d blocks\n', totalEmbedded, totalDigits, successfulBlocks);
    fprintf('    Actual embedding rate: %.4f bpp\n', (totalEmbedded * log2(config.modulusHigh)) / (M*N));
    
    % Store configuration
    configUsed = config;
    configUsed.embeddedDigits = totalEmbedded;
    configUsed.totalDigits = totalDigits;
end

function [newBlock, embeddedCount] = simpleEmbed(block, digits, delta)
    % HIGH-CAPACITY EMBEDDING: Use more pixels per block
    newBlock = block;
    [rows, cols] = size(block);
    embeddedCount = 0;
    totalPixels = rows * cols;
    
    % Determine how many pixels to use based on block size
    % Use 50% of pixels in smooth blocks, 25% in edge blocks
    if rows == 4 && cols == 4
        pixelsToUse = 8;  % Use 8 pixels in 4x4 blocks
    else
        pixelsToUse = min(4, totalPixels);
    end
    
    % Embed in multiple pixels
    for idx = 1:min(length(digits), pixelsToUse)
        % Use systematic pixel selection
        if idx == 1
            row = 1; col = 1;
        elseif idx == 2
            row = 1; col = cols;
        elseif idx == 3
            row = rows; col = 1;
        elseif idx == 4
            row = rows; col = cols;
        else
            % Additional pixels in middle rows/cols
            midRow = ceil(rows/2);
            midCol = ceil(cols/2);
            if idx == 5
                row = midRow; col = midCol;
            elseif idx == 6
                row = midRow; col = 1;
            elseif idx == 7
                row = 1; col = midCol;
            elseif idx == 8
                row = rows; col = midCol;
            end
        end
        
        pixelVal = block(row, col);
        
        % Enhanced predictor: Weighted average of context
        predVal = 0.5;
        validNeighbors = 0;
        sumWeights = 0;
        
        % Check left neighbor (weight: 0.3)
        if col > 1
            predVal = predVal + 0.3 * block(row, col-1);
            sumWeights = sumWeights + 0.3;
            validNeighbors = validNeighbors + 1;
        end
        
        % Check top neighbor (weight: 0.3)
        if row > 1
            predVal = predVal + 0.3 * block(row-1, col);
            sumWeights = sumWeights + 0.3;
            validNeighbors = validNeighbors + 1;
        end
        
        % Check diagonal neighbors (weight: 0.2 each)
        if row > 1 && col > 1
            predVal = predVal + 0.2 * block(row-1, col-1);
            sumWeights = sumWeights + 0.2;
        end
        
        if row > 1 && col < cols
            predVal = predVal + 0.2 * block(row-1, col+1);
            sumWeights = sumWeights + 0.2;
        end
        
        % Normalize if we have neighbors
        if sumWeights > 0
            predVal = predVal / sumWeights;
        end
        
        % Scale for better precision
        scaleFactor = 256;
        e_scaled = (pixelVal - predVal) * scaleFactor;
        e = round(e_scaled);
        
        % Modulus embedding
        r = mod(e, delta);
        d = floor(e / delta);
        s = digits(idx);
        
        % Calculate new prediction error
        if r >= s
            e_prime = d * delta + s;
        else
            e_prime = (d + 1) * delta + s;
        end
        
        % New pixel value (scaled back)
        newPixel = predVal + e_prime / scaleFactor;
        
        % Ensure valid range with minimal clipping
        if newPixel < 0
            newPixel = 0.0001;
        elseif newPixel > 1
            newPixel = 0.9999;
        end
        
        newBlock(row, col) = newPixel;
        embeddedCount = embeddedCount + 1;
    end
end

function [digits, bitsUsed] = convertBitsToDigits(bits, base)
    % Convert bitstream to base-Δ digits
    
    maxDigit = base - 1;
    bitsPerDigit = floor(log2(maxDigit));
    
    % Ensure we have enough bits
    numDigits = floor(length(bits) / bitsPerDigit);
    if numDigits == 0
        digits = [];
        bitsUsed = 0;
        return;
    end
    
    digits = zeros(1, numDigits);
    for i = 1:numDigits
        startIdx = (i-1)*bitsPerDigit + 1;
        endIdx = i*bitsPerDigit;
        
        % Extract bits for this digit
        bitGroup = bits(startIdx:endIdx);
        
        % Convert to decimal
        digitValue = 0;
        for b = 1:length(bitGroup)
            digitValue = digitValue * 2 + bitGroup(b);
        end
        
        % Modulo operation to ensure it's within [0, base-1]
        digits(i) = mod(digitValue, base);
    end
    
    bitsUsed = numDigits * bitsPerDigit;
end