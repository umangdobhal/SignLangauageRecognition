//
//  SpeechAnnouncer.swift
//  SignLanguageRecorder
//
//  Speaks recognized signs aloud. De-duping (speak each sign once while held)
//  is the classifier's job; this just wraps AVSpeechSynthesizer.
//

import AVFoundation

@MainActor
final class SpeechAnnouncer {

    private let synthesizer = AVSpeechSynthesizer()

    func speak(_ text: String) {
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        synthesizer.speak(utterance)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
    }
}
