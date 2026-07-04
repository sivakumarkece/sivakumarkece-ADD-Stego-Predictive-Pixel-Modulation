function saveResults(I_stego, metrics, config, filename, outputPath)
    % SAVERESULTS Save results to files
    
    [~, name, ~] = fileparts(filename);
    
    % Save stego image
    stegoPath = fullfile(outputPath, [name '_stego.png']);
    imwrite(I_stego, stegoPath);
    
    % Save metrics to CSV
    csvPath = fullfile(outputPath, [name '_metrics.csv']);
    
    % Create metrics table
    metricTable = struct2table(metrics);
    
    % Add filename and timestamp
    metricTable.filename = {filename};
    metricTable.timestamp = {datestr(now, 'yyyy-mm-dd HH:MM:SS')};
    
    % Add configuration parameters
    configFields = fieldnames(config);
    for i = 1:length(configFields)
        fieldName = configFields{i};
        metricTable.(['config_' fieldName]) = config.(fieldName);
    end
    
    % Write to CSV
    if exist(csvPath, 'file')
        % Append to existing file
        existingTable = readtable(csvPath);
        combinedTable = [existingTable; metricTable];
        writetable(combinedTable, csvPath);
    else
        % Create new file
        writetable(metricTable, csvPath);
    end
    
    fprintf('  Results saved to: %s\n', outputPath);
    fprintf('    - Stego image: %s\n', [name '_stego.png']);
    fprintf('    - Metrics: %s\n', [name '_metrics.csv']);
end