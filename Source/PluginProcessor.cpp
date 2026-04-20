#include "PluginEditor.h"
#include "PluginProcessor.h"

#include <cmath>

namespace
{
constexpr auto modeParamId = "mode";
constexpr auto frequencyParamId = "frequency";
constexpr auto isoSnapParamId = "isoSnap";
constexpr auto topologyParamId = "topology";
constexpr auto orderParamId = "order";
constexpr auto precisionParamId = "precision";
constexpr auto mixParamId = "mix";
constexpr auto outputGainParamId = "outputGain";

constexpr std::array<float, 10> octaveIsoCentres {
    31.5f, 63.0f, 125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f, 16000.0f
};

constexpr std::array<float, 28> thirdOctaveIsoCentres {
    25.0f, 31.5f, 40.0f, 50.0f, 63.0f, 80.0f, 100.0f, 125.0f, 160.0f, 200.0f,
    250.0f, 315.0f, 400.0f, 500.0f, 630.0f, 800.0f, 1000.0f, 1250.0f, 1600.0f, 2000.0f,
    2500.0f, 3150.0f, 4000.0f, 5000.0f, 6300.0f, 8000.0f, 10000.0f, 12500.0f
};
} // namespace

OctaveFilterAudioProcessor::SurgicalDesignerThread::SurgicalDesignerThread(OctaveFilterAudioProcessor& ownerProcessor)
    : juce::Thread("OctaveFilterSurgicalDesigner"), owner(ownerProcessor)
{
    startThread();
}

OctaveFilterAudioProcessor::SurgicalDesignerThread::~SurgicalDesignerThread()
{
    signalThreadShouldExit();
    notify();
    stopThread(2000);
}

void OctaveFilterAudioProcessor::SurgicalDesignerThread::requestDesign(SurgicalDesignRequest request)
{
    {
        const std::lock_guard<std::mutex> lock(requestMutex);
        latestRequest = request;
        hasPendingRequest = true;
    }

    notify();
}

void OctaveFilterAudioProcessor::SurgicalDesignerThread::run()
{
    while (! threadShouldExit())
    {
        SurgicalDesignRequest request;
        bool shouldProcess = false;

        {
            const std::lock_guard<std::mutex> lock(requestMutex);
            if (hasPendingRequest)
            {
                request = latestRequest;
                hasPendingRequest = false;
                shouldProcess = true;
            }
        }

        if (! shouldProcess)
        {
            wait(100);
            continue;
        }

        auto coefficients = OctaveFilterAudioProcessor::makeLinearPhaseBandPassCoefficients(owner.currentSampleRate,
                                                                                            request.lowerCutoffFrequency,
                                                                                            request.upperCutoffFrequency,
                                                                                            request.centreFrequency,
                                                                                            request.tapCount);

        if (threadShouldExit())
            break;

        owner.acceptDesignedSurgicalCoefficients(coefficients, request.version, request.tapCount);
    }
}

OctaveFilterAudioProcessor::OctaveFilterAudioProcessor()
    : AudioProcessor(BusesProperties().withInput("Input", juce::AudioChannelSet::stereo(), true)
                                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "Parameters", createParameterLayout()),
      surgicalDesigner(*this)
{
    syncSmoothersImmediately();
}

OctaveFilterAudioProcessor::~OctaveFilterAudioProcessor() = default;

void OctaveFilterAudioProcessor::prepareToPlay(double sampleRate, int)
{
    currentSampleRate = sampleRate;
    smoothedFrequency.reset(sampleRate, 0.03);
    smoothedMix.reset(sampleRate, 0.03);
    smoothedOutputGain.reset(sampleRate, 0.03);
    iirCrossfade = 1.0f;
    iirCrossfadeStep = static_cast<float>(1.0 / (0.02 * sampleRate));
    surgicalCrossfade = 1.0f;
    surgicalCrossfadeStep = static_cast<float>(1.0 / (0.02 * sampleRate));
    syncSmoothersImmediately();
    resetFilters();
    updateFilterConfiguration(true);
}

void OctaveFilterAudioProcessor::releaseResources()
{
}

bool OctaveFilterAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto mainIn = layouts.getMainInputChannelSet();
    const auto mainOut = layouts.getMainOutputChannelSet();

    if (mainIn != mainOut)
        return false;

    return mainIn == juce::AudioChannelSet::mono() || mainIn == juce::AudioChannelSet::stereo();
}

void OctaveFilterAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    updateSmoothers();
    updateFilterConfiguration();

    const auto totalInputChannels = getTotalNumInputChannels();
    const auto totalOutputChannels = getTotalNumOutputChannels();

    for (auto channel = totalInputChannels; channel < totalOutputChannels; ++channel)
        buffer.clear(channel, 0, buffer.getNumSamples());

    const auto surgicalModeActive = currentTopology == FilterTopology::surgicalIso;

    if (surgicalModeActive)
        publishPendingSurgicalCoefficients();

    smoothedFrequency.skip(buffer.getNumSamples());

    for (auto sampleIndex = 0; sampleIndex < buffer.getNumSamples(); ++sampleIndex)
    {
        const auto wetMix = smoothedMix.getNextValue();
        const auto dryMix = 1.0f - wetMix;
        const auto outputGain = smoothedOutputGain.getNextValue();

        for (auto channel = 0; channel < totalInputChannels; ++channel)
        {
            auto* channelData = buffer.getWritePointer(channel);
            const auto input = channelData[sampleIndex];
            const auto filtered = processTopologySample(channel, input);
            channelData[sampleIndex] = ((filtered * wetMix) + (input * dryMix)) * outputGain;
        }

        if (iirCrossfade < 1.0f)
        {
            iirCrossfade = juce::jmin(1.0f, iirCrossfade + iirCrossfadeStep);

            if (iirCrossfade >= 1.0f)
            {
                for (auto& filterBank : filterBanks)
                    filterBank.iirAIsActive = ! filterBank.iirAIsActive;
            }
        }

        if (surgicalModeActive && surgicalCrossfade < 1.0f)
        {
            surgicalCrossfade = juce::jmin(1.0f, surgicalCrossfade + surgicalCrossfadeStep);

            if (surgicalCrossfade >= 1.0f)
            {
                for (auto& filterBank : filterBanks)
                    filterBank.linearPhaseAIsActive = ! filterBank.linearPhaseAIsActive;
            }
        }
    }
}

juce::AudioProcessorEditor* OctaveFilterAudioProcessor::createEditor()
{
    return new OctaveFilterAudioProcessorEditor(*this);
}

bool OctaveFilterAudioProcessor::hasEditor() const
{
    return true;
}

const juce::String OctaveFilterAudioProcessor::getName() const
{
    return JucePlugin_Name;
}

bool OctaveFilterAudioProcessor::acceptsMidi() const
{
    return false;
}

bool OctaveFilterAudioProcessor::producesMidi() const
{
    return false;
}

bool OctaveFilterAudioProcessor::isMidiEffect() const
{
    return false;
}

double OctaveFilterAudioProcessor::getTailLengthSeconds() const
{
    return 0.0;
}

int OctaveFilterAudioProcessor::getNumPrograms()
{
    return 1;
}

int OctaveFilterAudioProcessor::getCurrentProgram()
{
    return 0;
}

void OctaveFilterAudioProcessor::setCurrentProgram(int)
{
}

const juce::String OctaveFilterAudioProcessor::getProgramName(int)
{
    return {};
}

void OctaveFilterAudioProcessor::changeProgramName(int, const juce::String&)
{
}

void OctaveFilterAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    if (auto xml = apvts.copyState().createXml())
        copyXmlToBinary(*xml, destData);
}

void OctaveFilterAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary(data, sizeInBytes))
        if (xml->hasTagName(apvts.state.getType()))
            apvts.replaceState(juce::ValueTree::fromXml(*xml));

    syncSmoothersImmediately();
    updateFilterConfiguration(true);
}

juce::AudioProcessorValueTreeState::ParameterLayout OctaveFilterAudioProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> parameters;

    parameters.push_back(std::make_unique<juce::AudioParameterChoice>(
        modeParamId,
        "Mode",
        juce::StringArray { "Octave", "1/3 Octave" },
        0));

    parameters.push_back(std::make_unique<juce::AudioParameterFloat>(
        frequencyParamId,
        "Centre Frequency",
        juce::NormalisableRange<float>(20.0f, 20000.0f, 0.0f, 0.25f),
        1000.0f,
        juce::AudioParameterFloatAttributes().withLabel("Hz")));

    parameters.push_back(std::make_unique<juce::AudioParameterBool>(
        isoSnapParamId,
        "ISO Snap",
        true));

    parameters.push_back(std::make_unique<juce::AudioParameterChoice>(
        topologyParamId,
        "Topology",
        juce::StringArray { "Constant-Q", "Butterworth Band", "Phase-Matched LR", "Surgical ISO" },
        0));

    parameters.push_back(std::make_unique<juce::AudioParameterChoice>(
        orderParamId,
        "Order",
        juce::StringArray { "12 dB/Oct", "24 dB/Oct", "36 dB/Oct", "48 dB/Oct",
                            "60 dB/Oct", "72 dB/Oct", "84 dB/Oct", "96 dB/Oct" },
        3));

    parameters.push_back(std::make_unique<juce::AudioParameterChoice>(
        precisionParamId,
        "Surgical Precision",
        juce::StringArray { "High FIR", "Ultra FIR", "Maximum FIR" },
        1));

    parameters.push_back(std::make_unique<juce::AudioParameterFloat>(
        mixParamId,
        "Mix",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.01f),
        100.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    parameters.push_back(std::make_unique<juce::AudioParameterFloat>(
        outputGainParamId,
        "Output",
        juce::NormalisableRange<float>(-24.0f, 24.0f, 0.01f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    return { parameters.begin(), parameters.end() };
}

juce::String OctaveFilterAudioProcessor::getFrequencyLabelText() const
{
    const auto effectiveFrequency = getEffectiveFrequencyHz(smoothedFrequency.getTargetValue());
    const auto value = effectiveFrequency >= 1000.0f ? effectiveFrequency / 1000.0f : effectiveFrequency;
    const auto suffix = effectiveFrequency >= 1000.0f ? " kHz" : " Hz";
    const auto isoText = (isoSnapEnabled || currentTopology == FilterTopology::surgicalIso) ? " ISO" : "";
    const auto exactText = currentTopology == FilterTopology::surgicalIso ? " Exact" : "";
    return juce::String(value, effectiveFrequency >= 1000.0f ? 2 : 1) + suffix + isoText + exactText;
}

uint64_t OctaveFilterAudioProcessor::getResponseRevision() const
{
    return responseRevision.load();
}

std::vector<double> OctaveFilterAudioProcessor::getResponseMagnitudes(const std::vector<double>& frequencies) const
{
    std::vector<double> magnitudes(frequencies.size(), -48.0);

    if (frequencies.empty())
        return magnitudes;

    const auto centreFrequency = getEffectiveFrequencyHz(smoothedFrequency.getTargetValue());
    const auto [lowerEdge, upperEdge] = getBandEdges(centreFrequency);
    const auto bandPass = makeBandPassCoefficients(currentSampleRate,
                                                   centreFrequency,
                                                   qForBandwidth(bandwidthInOctavesForMode(currentMode)));
    const auto highPass = makeHighPassCoefficients(currentSampleRate, lowerEdge, juce::MathConstants<float>::sqrt2);
    const auto lowPass = makeLowPassCoefficients(currentSampleRate, upperEdge, juce::MathConstants<float>::sqrt2);
    const auto stageCount = getEffectiveStageCount();

    std::vector<double> frequencyBuffer(frequencies.begin(), frequencies.end());
    std::vector<double> sectionMagnitudes(frequencies.size(), 0.0);

    if (currentTopology == FilterTopology::constantQ)
    {
        bandPass->getMagnitudeForFrequencyArray(frequencyBuffer.data(),
                                                sectionMagnitudes.data(),
                                                frequencyBuffer.size(),
                                                currentSampleRate);

        for (size_t i = 0; i < frequencyBuffer.size(); ++i)
            magnitudes[i] = juce::Decibels::gainToDecibels(std::pow(sectionMagnitudes[i], stageCount), -48.0);

        return magnitudes;
    }

    if (currentTopology == FilterTopology::surgicalIso)
    {
        typename FIRCoefficients::Ptr surgicalCoefficients;

        {
            const std::lock_guard<std::mutex> lock(activeSurgicalMutex);
            surgicalCoefficients = activeSurgicalCoefficients;
        }

        if (surgicalCoefficients != nullptr)
        {
            surgicalCoefficients->getMagnitudeForFrequencyArray(frequencyBuffer.data(),
                                                                magnitudes.data(),
                                                                frequencyBuffer.size(),
                                                                currentSampleRate);

            for (auto& magnitude : magnitudes)
                magnitude = juce::Decibels::gainToDecibels(magnitude, -120.0);

            return magnitudes;
        }
    }

    std::vector<double> hpMagnitudes(frequencies.size(), 0.0);
    std::vector<double> lpMagnitudes(frequencies.size(), 0.0);
    highPass->getMagnitudeForFrequencyArray(frequencyBuffer.data(),
                                            hpMagnitudes.data(),
                                            frequencyBuffer.size(),
                                            currentSampleRate);
    lowPass->getMagnitudeForFrequencyArray(frequencyBuffer.data(),
                                           lpMagnitudes.data(),
                                           frequencyBuffer.size(),
                                           currentSampleRate);

    for (size_t i = 0; i < frequencyBuffer.size(); ++i)
    {
        auto gain = std::pow(hpMagnitudes[i], stageCount) * std::pow(lpMagnitudes[i], stageCount);
        magnitudes[i] = juce::Decibels::gainToDecibels(gain, -48.0);
    }

    return magnitudes;
}

void OctaveFilterAudioProcessor::syncSmoothersImmediately()
{
    const auto frequency = apvts.getRawParameterValue(frequencyParamId)->load();
    const auto mix = apvts.getRawParameterValue(mixParamId)->load() * 0.01f;
    const auto gainDb = apvts.getRawParameterValue(outputGainParamId)->load();

    smoothedFrequency.setCurrentAndTargetValue(frequency);
    smoothedMix.setCurrentAndTargetValue(mix);
    smoothedOutputGain.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(gainDb));
}

void OctaveFilterAudioProcessor::updateSmoothers()
{
    const auto frequency = apvts.getRawParameterValue(frequencyParamId)->load();
    const auto mix = apvts.getRawParameterValue(mixParamId)->load() * 0.01f;
    const auto gainDb = apvts.getRawParameterValue(outputGainParamId)->load();

    smoothedFrequency.setTargetValue(frequency);
    smoothedMix.setTargetValue(mix);
    smoothedOutputGain.setTargetValue(juce::Decibels::decibelsToGain(gainDb));
}

void OctaveFilterAudioProcessor::updateFilterConfiguration(bool forceReset)
{
    const auto modeIndex = static_cast<int>(apvts.getRawParameterValue(modeParamId)->load());
    const auto topologyIndex = static_cast<int>(apvts.getRawParameterValue(topologyParamId)->load());
    const auto orderIndex = static_cast<int>(apvts.getRawParameterValue(orderParamId)->load());
    const auto precisionIndex = static_cast<int>(apvts.getRawParameterValue(precisionParamId)->load());
    const auto requestedSnap = apvts.getRawParameterValue(isoSnapParamId)->load() >= 0.5f;

    const auto newMode = modeIndex == 0 ? FilterMode::octave : FilterMode::thirdOctave;
    const auto newStageCount = juce::jlimit(1, static_cast<int>(maxStages), orderIndex + 1);
    const auto newTopology = topologyFromIndex(topologyIndex);
    const auto snapEnabled = requestedSnap || newTopology == FilterTopology::surgicalIso;

    const auto modeChanged = newMode != currentMode;
    const auto orderChanged = newStageCount != currentStageCount;
    const auto topologyChanged = newTopology != currentTopology;
    const auto snapChanged = snapEnabled != isoSnapEnabled;
    const auto precisionChanged = precisionIndex != surgicalPrecisionIndex;

    currentMode = newMode;
    currentStageCount = newStageCount;
    currentTopology = newTopology;
    isoSnapEnabled = snapEnabled;
    surgicalPrecisionIndex = precisionIndex;

    if (forceReset || modeChanged || orderChanged || topologyChanged || snapChanged || precisionChanged)
        resetFilters();

    const auto targetFrequency = getEffectiveFrequencyHz(smoothedFrequency.getTargetValue());
    const auto [targetLowerEdge, targetUpperEdge] = getBandEdges(targetFrequency);
    const auto needsCoefficientUpdate = forceReset
                                        || configuredFrequencyHz < 0.0f
                                        || std::abs(targetFrequency - configuredFrequencyHz) > 0.01f
                                        || std::abs(targetLowerEdge - configuredLowerCutoffHz) > 0.01f
                                        || std::abs(targetUpperEdge - configuredUpperCutoffHz) > 0.01f
                                        || modeChanged
                                        || orderChanged
                                        || topologyChanged
                                        || snapChanged
                                        || precisionChanged;

    if (needsCoefficientUpdate)
        updateAllCoefficients(targetFrequency);
}

void OctaveFilterAudioProcessor::resetFilters()
{
    configuredFrequencyHz = -1.0f;
    configuredLowerCutoffHz = -1.0f;
    configuredUpperCutoffHz = -1.0f;
    currentSurgicalDesignVersion = 0;
    configuredFIRTapCount = 0;
    iirFilterReady = false;
    iirCrossfade = 1.0f;
    surgicalFilterReady = false;
    surgicalCrossfade = 1.0f;
    pendingSurgicalCoefficients = nullptr;
    pendingSurgicalVersion = 0;
    pendingSurgicalTapCount = 0;
    surgicalSwapPending.store(false);
    activeSurgicalCoefficients = nullptr;
    responseRevision.fetch_add(1);

    for (auto& filterBank : filterBanks)
    {
        for (auto* filterArray : { &filterBank.highPassA, &filterBank.highPassB,
                                   &filterBank.lowPassA, &filterBank.lowPassB,
                                   &filterBank.bandPassA, &filterBank.bandPassB })
        {
            for (auto& filter : *filterArray)
            {
                filter.reset();
                filter.coefficients = new Coefficients(1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            }
        }

        filterBank.iirAIsActive = true;
        filterBank.linearPhaseA = FIRFilter();
        filterBank.linearPhaseB = FIRFilter();
        filterBank.linearPhaseA.reset();
        filterBank.linearPhaseB.reset();
        filterBank.linearPhaseAIsActive = true;
    }
}

float OctaveFilterAudioProcessor::getEffectiveFrequencyHz(float rawFrequency) const
{
    const auto limited = juce::jlimit(20.0f, static_cast<float>(0.475 * currentSampleRate), rawFrequency);
    return isoSnapEnabled ? snapToIsoCentreFrequency(limited, currentMode) : limited;
}

std::pair<float, float> OctaveFilterAudioProcessor::getBandEdges(float centreFrequency) const
{
    const auto halfBandwidth = 0.5f * bandwidthInOctavesForMode(currentMode);
    const auto calibratedCentre = currentTopology == FilterTopology::surgicalIso
                                      ? snapToIsoCentreFrequency(centreFrequency, currentMode)
                                      : centreFrequency;
    const auto lower = calibratedCentre / std::pow(2.0f, halfBandwidth);
    const auto upper = calibratedCentre * std::pow(2.0f, halfBandwidth);

    return {
        juce::jlimit(10.0f, static_cast<float>(0.49 * currentSampleRate), lower),
        juce::jlimit(10.0f, static_cast<float>(0.49 * currentSampleRate), upper)
    };
}

int OctaveFilterAudioProcessor::getEffectiveStageCount() const
{
    if (currentTopology == FilterTopology::linkwitzRiley)
        return juce::jlimit(1, static_cast<int>(maxStages), currentStageCount + (currentStageCount % 2));

    return currentStageCount;
}

int OctaveFilterAudioProcessor::getEffectiveFIRTapCount() const
{
    switch (surgicalPrecisionIndex)
    {
        case 0: return 511;
        case 2: return 2047;
        default: return 1023;
    }
}

float OctaveFilterAudioProcessor::processTopologySample(int channel, float inputSample)
{
    auto& filterBank = filterBanks[static_cast<size_t>(channel)];
    const auto stageCount = getEffectiveStageCount();

    auto processIIRBank = [&] (bool useActiveBank, bool useBandPass, bool useHighPass, bool useLowPass)
    {
        auto value = inputSample;
        auto& bandPass = useActiveBank == filterBank.iirAIsActive ? filterBank.bandPassA : filterBank.bandPassB;
        auto& highPass = useActiveBank == filterBank.iirAIsActive ? filterBank.highPassA : filterBank.highPassB;
        auto& lowPass = useActiveBank == filterBank.iirAIsActive ? filterBank.lowPassA : filterBank.lowPassB;

        if (useBandPass)
            for (auto stage = 0; stage < stageCount; ++stage)
                value = bandPass[static_cast<size_t>(stage)].processSample(value);

        if (useHighPass)
            for (auto stage = 0; stage < stageCount; ++stage)
                value = highPass[static_cast<size_t>(stage)].processSample(value);

        if (useLowPass)
            for (auto stage = 0; stage < stageCount; ++stage)
                value = lowPass[static_cast<size_t>(stage)].processSample(value);

        return value;
    };

    auto processCrossfadedIIR = [&] (bool useBandPass, bool useHighPass, bool useLowPass)
    {
        if (! iirFilterReady)
            return inputSample;

        const auto activeSample = processIIRBank(true, useBandPass, useHighPass, useLowPass);

        if (iirCrossfade < 1.0f)
        {
            const auto standbySample = processIIRBank(false, useBandPass, useHighPass, useLowPass);
            return (activeSample * (1.0f - iirCrossfade)) + (standbySample * iirCrossfade);
        }

        return activeSample;
    };

    if (currentTopology == FilterTopology::constantQ)
        return processCrossfadedIIR(true, false, false);

    if (currentTopology == FilterTopology::surgicalIso)
    {
        if (! surgicalFilterReady)
            return processCrossfadedIIR(true, true, true);

        auto& activeFilter = filterBank.linearPhaseAIsActive ? filterBank.linearPhaseA : filterBank.linearPhaseB;
        auto& standbyFilter = filterBank.linearPhaseAIsActive ? filterBank.linearPhaseB : filterBank.linearPhaseA;
        const auto activeSample = activeFilter.processSample(inputSample);

        if (surgicalCrossfade < 1.0f)
        {
            const auto standbySample = standbyFilter.processSample(inputSample);
            const auto blended = (activeSample * (1.0f - surgicalCrossfade)) + (standbySample * surgicalCrossfade);
            return blended;
        }

        return activeSample;
    }

    return processCrossfadedIIR(false, true, true);
}

void OctaveFilterAudioProcessor::updateAllCoefficients(float centreFrequency)
{
    configuredFrequencyHz = currentTopology == FilterTopology::surgicalIso
                                ? snapToIsoCentreFrequency(centreFrequency, currentMode)
                                : centreFrequency;
    const auto [lowerEdge, upperEdge] = getBandEdges(configuredFrequencyHz);
    configuredLowerCutoffHz = lowerEdge;
    configuredUpperCutoffHz = upperEdge;
    responseRevision.fetch_add(1);

    const auto q = qForBandwidth(bandwidthInOctavesForMode(currentMode));
    auto bandPass = makeBandPassCoefficients(currentSampleRate, configuredFrequencyHz, q);
    auto highPass = makeHighPassCoefficients(currentSampleRate, lowerEdge, juce::MathConstants<float>::sqrt2);
    auto lowPass = makeLowPassCoefficients(currentSampleRate, upperEdge, juce::MathConstants<float>::sqrt2);

    for (auto& filterBank : filterBanks)
    {
        auto assignIIRCoefficients = [] (auto& filterArray, const auto& coefficients)
        {
            for (auto& filter : filterArray)
            {
                *filter.coefficients = *coefficients;
                filter.reset();
            }
        };

        if (! iirFilterReady)
        {
            assignIIRCoefficients(filterBank.bandPassA, bandPass);
            assignIIRCoefficients(filterBank.bandPassB, bandPass);
            assignIIRCoefficients(filterBank.highPassA, highPass);
            assignIIRCoefficients(filterBank.highPassB, highPass);
            assignIIRCoefficients(filterBank.lowPassA, lowPass);
            assignIIRCoefficients(filterBank.lowPassB, lowPass);
        }
        else
        {
            auto& standbyBandPass = filterBank.iirAIsActive ? filterBank.bandPassB : filterBank.bandPassA;
            auto& standbyHighPass = filterBank.iirAIsActive ? filterBank.highPassB : filterBank.highPassA;
            auto& standbyLowPass = filterBank.iirAIsActive ? filterBank.lowPassB : filterBank.lowPassA;
            assignIIRCoefficients(standbyBandPass, bandPass);
            assignIIRCoefficients(standbyHighPass, highPass);
            assignIIRCoefficients(standbyLowPass, lowPass);
        }
    }

    if (! iirFilterReady)
        iirFilterReady = true;
    else
        iirCrossfade = 0.0f;

    if (currentTopology == FilterTopology::surgicalIso)
        queueSurgicalDesign(configuredFrequencyHz, lowerEdge, upperEdge);
}

float OctaveFilterAudioProcessor::bandwidthInOctavesForMode(FilterMode mode)
{
    return mode == FilterMode::octave ? 1.0f : (1.0f / 3.0f);
}

float OctaveFilterAudioProcessor::qForBandwidth(float bandwidthInOctaves)
{
    const auto bandwidthFactor = std::pow(2.0f, bandwidthInOctaves);
    return std::sqrt(bandwidthFactor) / (bandwidthFactor - 1.0f);
}

float OctaveFilterAudioProcessor::snapToIsoCentreFrequency(float frequency, FilterMode mode)
{
    const auto& centres = getIsoCentres(mode);
    auto nearest = centres.front();
    auto nearestDistance = std::abs(nearest - frequency);

    for (const auto centre : centres)
    {
        const auto distance = std::abs(centre - frequency);
        if (distance < nearestDistance)
        {
            nearestDistance = distance;
            nearest = centre;
        }
    }

    return nearest;
}

const std::vector<float>& OctaveFilterAudioProcessor::getIsoCentres(FilterMode mode)
{
    static const std::vector<float> octaveCentres(octaveIsoCentres.begin(), octaveIsoCentres.end());
    static const std::vector<float> thirdOctaveCentres(thirdOctaveIsoCentres.begin(), thirdOctaveIsoCentres.end());
    return mode == FilterMode::octave ? octaveCentres : thirdOctaveCentres;
}

OctaveFilterAudioProcessor::FIRCoefficients::Ptr
OctaveFilterAudioProcessor::makeLinearPhaseBandPassCoefficients(double sampleRate,
                                                                float lowerCutoffFrequency,
                                                                float upperCutoffFrequency,
                                                                float centreFrequency,
                                                                int tapCount)
{
    const auto oddTapCount = (tapCount % 2 == 0) ? (tapCount + 1) : tapCount;
    std::vector<float> taps(static_cast<size_t>(oddTapCount), 0.0f);
    const auto halfOrder = 0.5 * static_cast<double>(oddTapCount - 1);
    const auto lowerNormalised = static_cast<double>(lowerCutoffFrequency) / sampleRate;
    const auto upperNormalised = static_cast<double>(upperCutoffFrequency) / sampleRate;

    for (int n = 0; n < oddTapCount; ++n)
    {
        const auto offset = static_cast<double>(n) - halfOrder;

        auto sinc = [] (double x)
        {
            if (std::abs(x) < 1.0e-8)
                return 1.0;

            return std::sin(juce::MathConstants<double>::pi * x) / (juce::MathConstants<double>::pi * x);
        };

        const auto ideal = (2.0 * upperNormalised * sinc(2.0 * upperNormalised * offset))
                           - (2.0 * lowerNormalised * sinc(2.0 * lowerNormalised * offset));
        const auto phase = (juce::MathConstants<double>::twoPi * static_cast<double>(n)) / static_cast<double>(oddTapCount - 1);
        const auto window = 0.42 - (0.5 * std::cos(phase)) + (0.08 * std::cos(2.0 * phase));

        taps[static_cast<size_t>(n)] = static_cast<float>(ideal * window);
    }

    auto coeffs = new FIRCoefficients(taps.data(), taps.size());
    const auto magnitude = coeffs->getMagnitudeForFrequency(static_cast<double>(centreFrequency), sampleRate);

    if (magnitude > 1.0e-6)
    {
        const auto gain = 1.0 / magnitude;
        for (auto& tap : coeffs->coefficients)
            tap = static_cast<float>(static_cast<double>(tap) * gain);
    }

    return coeffs;
}

void OctaveFilterAudioProcessor::publishPendingSurgicalCoefficients()
{
    if (! surgicalSwapPending.exchange(false))
        return;

    typename FIRCoefficients::Ptr coefficientsToApply;
    uint64_t versionToApply = 0;
    int tapCountToApply = 0;

    {
        const std::lock_guard<std::mutex> lock(surgicalResultMutex);
        coefficientsToApply = pendingSurgicalCoefficients;
        versionToApply = pendingSurgicalVersion;
        tapCountToApply = pendingSurgicalTapCount;
    }

    if (coefficientsToApply == nullptr || versionToApply != currentSurgicalDesignVersion)
        return;

    for (auto& filterBank : filterBanks)
    {
        auto& standbyFilter = filterBank.linearPhaseAIsActive ? filterBank.linearPhaseB : filterBank.linearPhaseA;
        standbyFilter.coefficients = coefficientsToApply;
        standbyFilter.reset();
    }

    configuredFIRTapCount = tapCountToApply;
    surgicalCrossfade = 0.0f;
    surgicalFilterReady = true;
    responseRevision.fetch_add(1);

    {
        const std::lock_guard<std::mutex> lock(activeSurgicalMutex);
        activeSurgicalCoefficients = coefficientsToApply;
    }
}

void OctaveFilterAudioProcessor::queueSurgicalDesign(float centreFrequency,
                                                     float lowerCutoffFrequency,
                                                     float upperCutoffFrequency)
{
    configuredFIRTapCount = getEffectiveFIRTapCount();
    ++currentSurgicalDesignVersion;

    surgicalDesigner.requestDesign({ centreFrequency,
                                     lowerCutoffFrequency,
                                     upperCutoffFrequency,
                                     configuredFIRTapCount,
                                     currentSurgicalDesignVersion });
}

void OctaveFilterAudioProcessor::acceptDesignedSurgicalCoefficients(typename FIRCoefficients::Ptr coefficients,
                                                                    uint64_t version,
                                                                    int tapCount)
{
    const std::lock_guard<std::mutex> lock(surgicalResultMutex);
    pendingSurgicalCoefficients = coefficients;
    pendingSurgicalVersion = version;
    pendingSurgicalTapCount = tapCount;
    surgicalSwapPending.store(true);
}

OctaveFilterAudioProcessor::Coefficients::Ptr
OctaveFilterAudioProcessor::makeBandPassCoefficients(double sampleRate, float centreFrequency, float q)
{
    const auto w0 = juce::MathConstants<double>::twoPi * static_cast<double>(centreFrequency) / sampleRate;
    const auto sinW0 = std::sin(w0);
    const auto cosW0 = std::cos(w0);
    const auto alpha = sinW0 / (2.0 * static_cast<double>(q));
    const auto numerator = sinW0 * 0.5;

    const auto a0 = 1.0 + alpha;
    const auto a1 = -2.0 * cosW0;
    const auto a2 = 1.0 - alpha;

    const auto b0 = numerator;
    const auto b1 = 0.0;
    const auto b2 = -numerator;

    return new Coefficients(static_cast<float>(b0 / a0),
                            static_cast<float>(b1 / a0),
                            static_cast<float>(b2 / a0),
                            static_cast<float>(1.0),
                            static_cast<float>(a1 / a0),
                            static_cast<float>(a2 / a0));
}

OctaveFilterAudioProcessor::Coefficients::Ptr
OctaveFilterAudioProcessor::makeHighPassCoefficients(double sampleRate, float cutoffFrequency, float q)
{
    return Coefficients::makeHighPass(sampleRate, cutoffFrequency, q);
}

OctaveFilterAudioProcessor::Coefficients::Ptr
OctaveFilterAudioProcessor::makeLowPassCoefficients(double sampleRate, float cutoffFrequency, float q)
{
    return Coefficients::makeLowPass(sampleRate, cutoffFrequency, q);
}

OctaveFilterAudioProcessor::FilterTopology OctaveFilterAudioProcessor::topologyFromIndex(int index)
{
    switch (index)
    {
        case 1: return FilterTopology::butterworth;
        case 2: return FilterTopology::linkwitzRiley;
        case 3: return FilterTopology::surgicalIso;
        default: return FilterTopology::constantQ;
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new OctaveFilterAudioProcessor();
}
