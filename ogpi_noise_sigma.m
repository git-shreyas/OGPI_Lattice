function s = ogpi_noise_sigma(Yclean,level)
%OGPI_NOISE_SIGMA  Common absolute sensor noise floor: level x global rms of the clean response (all channels).
s = level*sqrt(mean(Yclean(:).^2))*ones(size(Yclean,1),1);
end
