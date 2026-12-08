// FIJI script to add multipoint coordinates from CSV to images or manually
// This script can read a CSV file with detection coordinates and add them to ROI Manager
// Allows working with or without a CSV file
// Modified to ask user about each center coordinate and save only selected points
// Also allows adding new points manually and removing misclicked points
// Includes threshold adjustment and proper overlay handling

// Ask user if they want to use a CSV file
useCSV = getBoolean("Do you want to use a CSV file with coordinates?", "Yes", "No");

confidenceThreshold = 0.85;
skipLowConfidence = true;

if (useCSV) {
    // Ask user for confidence threshold
    Dialog.create("Confidence Threshold");
    Dialog.addMessage("Set a minimum confidence threshold (0-1)");
    Dialog.addSlider("Minimum confidence:", 0, 1, 0.85);
    Dialog.addCheckbox("Skip points below threshold (otherwise will still ask)", true);
    Dialog.show();
    confidenceThreshold = Dialog.getNumber();
    skipLowConfidence = Dialog.getCheckbox();
    
    // Ask user to select the CSV file
    csvPath = File.openDialog("Select the CSV file with coordinates");
}

// Ask user to select the directory containing the images
imageDir = getDirectory("Select the directory containing your images");

// Create output directory for marked images
markedImagesDir = imageDir + File.separator + "marked_images" + File.separator;
File.makeDirectory(markedImagesDir);
if (!File.exists(markedImagesDir)) {
    exit("Error: Could not create directory for marked images: " + markedImagesDir);
}
print("Created directory for marked images: " + markedImagesDir);

// Variables for image tracking
uniqueImageNames = newArray(0);
coordMap = newArray(0);

if (useCSV) {
    // Read the CSV file
    csv = File.openAsString(csvPath);
    lines = split(csv, "\n");
    header = lines[0];
    columns = split(header, ",");
    
    // Parse header to find column indices
    imageFilenameIndex = -1;
    centerXIndex = -1;
    centerYIndex = -1;
    confidenceIndex = -1;
    patchXStartIndex = -1;
    patchYStartIndex = -1;
    
    for (i = 0; i < columns.length; i++) {
        columnName = toLowerCase(columns[i]);
        if (indexOf(columnName, "image_filename") >= 0) {
            imageFilenameIndex = i;
        } else if (indexOf(columnName, "center_x") >= 0) {
            centerXIndex = i;
        } else if (indexOf(columnName, "center_y") >= 0) {
            centerYIndex = i;
        } else if (indexOf(columnName, "confidence") >= 0) {
            confidenceIndex = i;
        } else if (indexOf(columnName, "patch_x_start") >= 0) {
            patchXStartIndex = i;
        } else if (indexOf(columnName, "patch_y_start") >= 0) {
            patchYStartIndex = i;
        }
    }
    
    // Check if we found all required columns
    if (imageFilenameIndex == -1 || centerXIndex == -1 || centerYIndex == -1) {
        exit("Error: Could not find all required columns in the CSV file.\n" +
             "Required columns: image_filename, center_x, center_y");
    }
    
    // Group the data by image filename
    imageMap = newArray(0);
    
    for (i = 1; i < lines.length; i++) {
        if (lines[i].length > 0) {
            values = split(lines[i], ",");
            
            // Skip if we don't have enough values
            maxIndex = imageFilenameIndex;
            if (centerXIndex > maxIndex) maxIndex = centerXIndex;
            if (centerYIndex > maxIndex) maxIndex = centerYIndex;
            
            if (values.length <= maxIndex) {
                continue;
            }
            
            imageName = values[imageFilenameIndex];
            centerX = parseFloat(values[centerXIndex]);
            centerY = parseFloat(values[centerYIndex]);
            
            // Add confidence if available
            confidence = "";
            if (confidenceIndex != -1 && values.length > confidenceIndex) {
                confidence = values[confidenceIndex];
            }
            
            // Add to our maps
            imageMap = Array.concat(imageMap, imageName);
            coordData = imageName + ";" + centerX + ";" + centerY + ";" + confidence;
            coordMap = Array.concat(coordMap, coordData);
        }
    }
    
    // Get unique image names
    for (i = 0; i < imageMap.length; i++) {
        imageName = imageMap[i];
        isUnique = true;
        
        for (j = 0; j < uniqueImageNames.length; j++) {
            if (uniqueImageNames[j] == imageName) {
                isUnique = false;
                break;
            }
        }
        
        if (isUnique) {
            uniqueImageNames = Array.concat(uniqueImageNames, imageName);
        }
    }
} else {
    // If not using CSV, ask user to select images directly
    imageFiles = getFileList(imageDir);
    Dialog.create("Select Images");
    Dialog.addMessage("Select images to process:");
    for (i = 0; i < imageFiles.length; i++) {
        // Only add files, not directories, and only add image files
        if (!File.isDirectory(imageDir + imageFiles[i]) && 
            (endsWith(imageFiles[i], ".tif") || endsWith(imageFiles[i], ".jpg") || 
             endsWith(imageFiles[i], ".png") || endsWith(imageFiles[i], ".tiff") || 
             endsWith(imageFiles[i], ".jpeg"))) {
            Dialog.addCheckbox(imageFiles[i], true);
        }
    }
    Dialog.show();
    
    // Build the list of selected image names
    for (i = 0; i < imageFiles.length; i++) {
        if (!File.isDirectory(imageDir + imageFiles[i]) && 
            (endsWith(imageFiles[i], ".tif") || endsWith(imageFiles[i], ".jpg") || 
             endsWith(imageFiles[i], ".png") || endsWith(imageFiles[i], ".tiff") || 
             endsWith(imageFiles[i], ".jpeg"))) {
            if (Dialog.getCheckbox()) {
                uniqueImageNames = Array.concat(uniqueImageNames, imageFiles[i]);
            }
        }
    }
}

// Process each unique image
for (i = 0; i < uniqueImageNames.length; i++) {
    currentImage = uniqueImageNames[i];
    print("Processing image: " + currentImage);
    
    // Open the image
    imageFullPath = imageDir + File.separator + currentImage;
    if (File.exists(imageFullPath)) {
        open(imageFullPath);
        
        // Get image properties
        getDimensions(width, height, channels, slices, frames);
        
        // Set to DAPI channel (2nd channel) if it's a multi-channel image
        if (channels > 1) {
            Stack.setChannel(2); // Set to channel 2 (DAPI)
            print("Setting to DAPI channel (2)");
        }
        
        // Set to middle slice if it's a stack
        if (slices > 1) {
            middleSlice = round(slices/2);
            Stack.setSlice(middleSlice);
            print("Setting to middle slice: " + middleSlice);
        }
        
        // Clear any existing overlays
        run("Select None");
        run("Remove Overlay");
        print("Cleared any existing overlays");
        
        // Clear ROI Manager if it exists
        if (roiManager("count") > 0) {
            roiManager("Deselect");
            roiManager("Delete");
            print("Cleared existing ROIs from ROI Manager");
        }
        
        // Allow user to adjust threshold before adding points
        waitForUser("Adjust Threshold", "Please adjust the threshold if needed (Image > Adjust > Threshold)\n" +
                   "Click OK when done to proceed with point selection.");
    } else {
        print("Warning: Image not found: " + imageFullPath);
        continue;
    }
    
    // Create a new MultiPointRoi for selected points
    selectedROIs = newArray(0);
    count = 0;
    
    // Configure multipoint tool with proper settings
    run("Point Tool...", "type=Circle color=Red size=Medium label stack");
    run("Options...", "iterations=1 count=1 black edm=Overwrite do=Nothing");
    setTool("multipoint");
    
    // Go through each center coordinate and ask user if they want to include it
    if (useCSV) {
        for (j = 0; j < coordMap.length; j++) {
            coordData = split(coordMap[j], ";");
            if (coordData[0] == currentImage) {
                // Get center coordinates
                x = parseFloat(coordData[1]);
                y = parseFloat(coordData[2]);
                
                // Get confidence if available
                confidenceStr = "";
                confidenceVal = 1.0; // Default to highest confidence if not specified
                
                if (coordData.length > 3 && coordData[3] != "") {
                    confidenceVal = parseFloat(coordData[3]);
                    confidenceStr = " (Confidence: " + coordData[3] + ")";
                }
                
                // Skip this point if confidence is below threshold and skipLowConfidence is true
                if (skipLowConfidence && confidenceVal < confidenceThreshold) {
                    print("Skipping point with confidence " + confidenceVal + " (below threshold " + confidenceThreshold + ")");
                    continue;
                }
                
                // Temporarily display the point
                run("Point Tool...", "type=Circle color=Red size=Medium label stack");
                makePoint(x, y);
                
                // Make sure the "Set stack position" option is checked (equivalent to Ctrl+Shift+Y)
                setOption("Stack Position", true);
                
                // Ask user if they want to include this point
                pointInfo = "Point at X=" + x + ", Y=" + y + confidenceStr;
                keepPoint = getBoolean("Include this point?\n" + pointInfo);
                
                if (keepPoint) {
                    // Add to ROI Manager if user says yes
                    roiManager("Add");
                    roiManager("Select", roiManager("count")-1);
                    roiManager("Rename", "Center_" + count);
                    selectedROIs = Array.concat(selectedROIs, roiManager("count")-1);
                    count++;
                } else {
                    // Remove the temporary point if user says no
                    run("Select None");
                }
            }
        }
    }
    
    // Ask if user wants to add new points manually
    addNewPoints = getBoolean("Do you want to add new center points manually?");
    
    if (addNewPoints) {
        // Configure multipoint tool
        run("Point Tool...", "type=Circle color=Green size=Medium label stack");
        setTool("multipoint");
        
        // Inform user about controls for adding/removing points
        showMessage("Adding Points Instructions",
            "Use the multipoint tool to add new points:\n" +
            "- Left-click to add points\n" +
            "- To delete a misclicked point:\n" +
            "  Hold down Ctrl while clicking on them\n" +
            "\nClick OK when you are done adding points.");
        
        waitForUser("Add Points", "Use the multipoint tool to add new points.\n" +
                   "Click OK when you are done adding points.");
        
        // If selection exists, add to ROI Manager
        if (selectionType() >= 0) {
            roiManager("Add");
            lastIndex = roiManager("count")-1;
            roiManager("Select", lastIndex);
            roiManager("Rename", "Manual_Points");
            selectedROIs = Array.concat(selectedROIs, lastIndex);
            print("Added manually selected points to ROI Manager");
        }
    }
    
    // If we have selected points, show them all
    if (selectedROIs.length > 0) {
        // Select all saved ROIs
        roiManager("Show All");
        
        
        // Ask if user wants to save the overlay
        saveOverlay = getBoolean("Save these " + selectedROIs.length + " point(s) as overlay?");
        
        if (saveOverlay) {
            // Add to overlay
            //run("Add Selection...", "stroke=red width=1");
            //run("Select None");
            run("From ROI Manager");
            
            // Create a copy of the image with overlay
            run("Duplicate...", "title=" + File.getNameWithoutExtension(currentImage) + "_marked.tif" + " duplicate");
            
            // Flatten the image with overlay
            flattenImage = getBoolean("Flatten image to one channel with points overlay?");
				if (flattenImage) {
   					 run("Flatten");
				}
            
            // Save the flattened image to the marked images directory
            markedFileName = markedImagesDir + File.getNameWithoutExtension(currentImage) + "_marked.tif";
            saveAs("Tiff", markedFileName);
            print("Image with overlay saved to: " + markedFileName);
            
            // Close the flattened image
            close();
            
            // Go back to original image
            selectWindow(currentImage);
            
            // Export point coordinates to a text file for reference
            savePointsToFile = getBoolean("Do you want to save the point coordinates to a text file?");
            if (savePointsToFile) {
                pointsFileName = markedImagesDir + File.getNameWithoutExtension(currentImage) + "_points.txt";
                File.open(pointsFileName);
                
                // Write header
                File.append("Point ID\tX\tY", pointsFileName);
                
                // Get all points from ROI Manager
                for (p = 0; p < selectedROIs.length; p++) {
                    roiManager("Select", selectedROIs[p]);
                    Roi.getCoordinates(xPoints, yPoints);
                    
                    // Get the ROI name
                    roiName = call("ij.plugin.frame.RoiManager.getName", selectedROIs[p]);
                    
                    // Write each point
                    for (q = 0; q < xPoints.length; q++) {
                        pointId = roiName + "_" + q;
                        File.append(pointId + "\t" + xPoints[q] + "\t" + yPoints[q], pointsFileName);
                    }
                }
                
                print("Point coordinates saved to: " + pointsFileName);
            }
        }
        
        // Save the selected ROIs
        roiPath = markedImagesDir + File.getNameWithoutExtension(currentImage) + "_ROIs.zip";
        roiManager("Save", roiPath);
        print("Selected ROIs saved to: " + roiPath);
    } else {
        print("No points were selected for image: " + currentImage);
    }
    
    // Close the image
    close();
}

print("Processing complete!");
showMessage("Script complete", "All images have been processed.\n" +
           "Selected center points have been saved as overlays.\n" +
           "Marked images are saved in: " + markedImagesDir);