// Smoke check that Fiji can run IJ1 macros the way FIJIDTAcc needs, from the command line.
// Prints PROBE lines; scripts/fiji_probe.sh reports which launch style works.
arg = getArgument();
print("PROBE arg=" + arg);
setBatchMode(true);
newImage("probe", "16-bit black", 64, 64, 2, 3, 1);
Stack.setPosition(2, 2, 1);
makePoint(10.5, 20.5);
Overlay.addSelection;
run("Select None");
run("To ROI Manager");
print("PROBE rois=" + roiManager("count"));
run("Select All");
roiManager("measure");
print("PROBE nResults=" + nResults);
Table.create("probe_table");
Table.set("a", 0, 1);
Table.save(arg + "probe.csv");
print("PROBE saved");
