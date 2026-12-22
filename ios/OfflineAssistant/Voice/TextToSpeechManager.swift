import AVFoundation
import Foundation

/// Local on-device text-to-speech wrapper via AVSpeechSynthesizer.
final class TextToSpeechManager {
    var isEnabled: Bool = false
    private let synthesizer = AVSpeechSynthesizer()

    func speak(_ text: String) {
        guard isEnabled, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        let utterance = AVSpeechUtterance(string: text)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        synthesizer.speak(utterance)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
    }
}
