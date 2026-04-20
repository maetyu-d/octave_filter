cmake_minimum_required(VERSION 3.22)

project(OctaveFilter VERSION 0.1.3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(OCTAVE_FILTER_JUCE_PATH "/Users/user/Documents/Fabric/JUCE" CACHE PATH "Path to a local JUCE checkout")

find_package(JUCE CONFIG QUIET)

if (NOT JUCE_FOUND)
    if (EXISTS "${OCTAVE_FILTER_JUCE_PATH}/CMakeLists.txt")
        add_subdirectory("${OCTAVE_FILTER_JUCE_PATH}" JUCE)
    else()
        message(FATAL_ERROR "JUCE not found. Set JUCE_DIR or OCTAVE_FILTER_JUCE_PATH to a local JUCE checkout.")
    endif()
endif()

juce_add_plugin(OctaveFilter
    COMPANY_NAME "matd.space"
    COMPANY_WEBSITE "https://matd.space"
    BUNDLE_ID "space.matd.octavefilter"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    VERSION "0.1.3"
    BUILD_VERSION "1.0.3"
    COPY_PLUGIN_AFTER_BUILD TRUE
    PLUGIN_MANUFACTURER_CODE MtDS
    PLUGIN_CODE OcFl
    FORMATS AU VST3 Standalone
    PRODUCT_NAME "Octave Filter")

target_sources(OctaveFilter
    PRIVATE
        Source/PluginEditor.cpp
        Source/PluginEditor.h
        Source/PluginProcessor.cpp
        Source/PluginProcessor.h)

target_compile_definitions(OctaveFilter
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_FORCE_USE_LEGACY_PARAM_IDS=1)

target_link_libraries(OctaveFilter
    PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

juce_generate_juce_header(OctaveFilter)
