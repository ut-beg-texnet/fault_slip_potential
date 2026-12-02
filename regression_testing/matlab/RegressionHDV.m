classdef RegressionHDV < handle
    % Minimal stand-in for the legacy FSP GUI handle class (hDV), so legacy
    % support functions that write into hDV.data can run headless.
    properties
        data
        hfig
    end
end
