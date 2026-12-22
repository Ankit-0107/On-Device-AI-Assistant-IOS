import AVFoundation
import EventKit
import Foundation
import UIKit
import UserNotifications

/// Executes AssistantAction intents using native iOS frameworks.
/// Note: iOS sandboxing is stricter than Android — arbitrary app discovery, Wi-Fi/Bluetooth
/// toggling, and third-party camera shutter triggers are not publicly available to apps.
final class AssistantToolExecutor {
    private let noteStorage = NoteStorage()
    private let eventStore = EKEventStore()

    // Known URL schemes declared in Info.plist LSApplicationQueriesSchemes
    private let urlSchemes: [String: String] = [
        "youtube": "youtube://",
        "whatsapp": "whatsapp://",
        "instagram": "instagram://",
        "maps": "maps://",
        "google maps": "comgooglemaps://",
        "spotify": "spotify://",
        "music": "music://",
        "mail": "mailto:",
        "notes": "mobilenotes://",
        "calendar": "calshow://",
        "photos": "photos-redirect://",
        "settings": UIApplication.openSettingsURLString
    ]

    func execute(_ action: AssistantAction, completion: @escaping (String) -> Void) {
        switch action {
        case .createNote(let text):
            noteStorage.saveNote(text)
            completion("Note saved: \"\(text)\"")

        case .getNotes:
            let notes = noteStorage.getNotes()
            if notes.isEmpty {
                completion("You don't have any saved notes.")
            } else {
                let body = notes.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")
                completion("Your notes:\n\n\(body)")
            }

        case .deleteNote(let index):
            if let deleted = noteStorage.deleteNote(at: index) {
                completion("Deleted note: \"\(deleted)\"")
            } else {
                completion("Invalid note number. You have \(noteStorage.getNotes().count) note(s).")
            }

        case .setAlarm(let hour, let minute, let label):
            scheduleNotification(
                title: label ?? "Alarm",
                body: String(format: "Alarm for %02d:%02d", hour, minute),
                hour: hour,
                minute: minute,
                completion: completion
            )

        case .setTimer(let seconds, let label):
            scheduleTimer(seconds: seconds, label: label ?? "Timer", completion: completion)

        case .createReminder(let text, let dueIso):
            createEventKitReminder(text: text, dueIso: dueIso, completion: completion)

        case .makeCall(let phoneNumber):
            openURLString("tel://\(phoneNumber.replacingOccurrences(of: " ", with: ""))",
                          ok: "Opening dialer for \(phoneNumber)...",
                          fail: "Unable to open dialer on this device.",
                          completion: completion)

        case .sendMessage(let phoneNumber, let message):
            let encoded = message.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""
            openURLString("sms:\(phoneNumber)&body=\(encoded)",
                          ok: "Opening Messages to \(phoneNumber)...",
                          fail: "Unable to open Messages on this device.",
                          completion: completion)

        case .openApp(let query):
            let key = query.lowercased().trimmingCharacters(in: .whitespaces)
            if let scheme = urlSchemes[key] {
                openURLString(scheme,
                              ok: "Opening \(query)...",
                              fail: "App \"\(query)\" is not installed or unavailable on iOS.",
                              completion: completion)
            } else {
                completion("iOS sandboxing prevents discovering arbitrary apps. Add a URL scheme for \"\(query)\" in Info.plist or use Shortcuts / App Intents.")
            }

        case .playMusic:
            openURLString("music://", ok: "Opening Apple Music...", fail: "Could not open Music app.", completion: completion)

        case .getDeviceInfo:
            completion(deviceInfoSummary())

        case .searchWeb(let query):
            let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""
            openURLString("https://www.google.com/search?q=\(encoded)",
                          ok: "Opening browser search for \"\(query)\" (requires internet).",
                          fail: "Failed to open browser.",
                          completion: completion)

        case .toggleFlashlight(let turnOn):
            completion(toggleTorch(turnOn))

        case .takePhoto:
            completion("Camera capture requires presenting an in-app UIImagePickerController / AVCaptureSession on iOS.")

        case .openSettings:
            openURLString(UIApplication.openSettingsURLString,
                          ok: "Opening app Settings...",
                          fail: "Unable to open Settings.",
                          completion: completion)

        case .setBrightness(let level):
            DispatchQueue.main.async {
                if let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene {
                    scene.screen.brightness = CGFloat(level) / 100.0
                    completion("Brightness set to \(level)%.")
                } else {
                    completion("Could not access active screen for brightness.")
                }
            }

        case .toggleWifi:
            openURLString(UIApplication.openSettingsURLString,
                          ok: "iOS restricts direct Wi-Fi toggling. Opened Settings instead.",
                          fail: "Unable to open Settings.",
                          completion: completion)

        case .toggleBluetooth:
            openURLString(UIApplication.openSettingsURLString,
                          ok: "iOS restricts direct Bluetooth toggling. Opened Settings instead.",
                          fail: "Unable to open Settings.",
                          completion: completion)

        case .searchDocuments(let query, let topK):
            completion("Document search (\"\(query)\", topK=\(topK)) will activate once local RAG indexing is added in Phase 3.")

        case .searchNotes(let query, let topK):
            completion("Note search (\"\(query)\", topK=\(topK)) will activate once FTS5/vector search is added in Phase 3.")
        }
    }

    private func openURLString(_ str: String, ok: String, fail: String, completion: @escaping (String) -> Void) {
        guard let url = URL(string: str) else {
            completion(fail)
            return
        }
        DispatchQueue.main.async {
            if UIApplication.shared.canOpenURL(url) {
                UIApplication.shared.open(url, options: [:]) { success in
                    completion(success ? ok : fail)
                }
            } else {
                completion(fail)
            }
        }
    }

    private func scheduleTimer(seconds: Int, label: String, completion: @escaping (String) -> Void) {
        let center = UNUserNotificationCenter.current()
        center.requestAuthorization(options: [.alert, .sound]) { granted, _ in
            guard granted else {
                completion("Notification permission denied; cannot schedule timer.")
                return
            }
            let content = UNMutableNotificationContent()
            content.title = label
            content.body = "Timer finished (\(seconds)s)."
            content.sound = .default
            let trigger = UNTimeIntervalNotificationTrigger(timeInterval: TimeInterval(max(1, seconds)), repeats: false)
            let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: trigger)
            center.add(req) { err in
                completion(err == nil ? "Timer notification set for \(seconds)s." : "Failed to set timer: \(err!.localizedDescription)")
            }
        }
    }

    private func scheduleNotification(title: String, body: String, hour: Int, minute: Int, completion: @escaping (String) -> Void) {
        let center = UNUserNotificationCenter.current()
        center.requestAuthorization(options: [.alert, .sound]) { granted, _ in
            guard granted else {
                completion("Notification permission denied; cannot schedule alarm.")
                return
            }
            var comps = DateComponents()
            comps.hour = hour
            comps.minute = minute
            let content = UNMutableNotificationContent()
            content.title = title
            content.body = body
            content.sound = .default
            let trigger = UNCalendarNotificationTrigger(dateMatching: comps, repeats: false)
            let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: trigger)
            center.add(req) { err in
                let formatted = String(format: "%02d:%02d", hour, minute)
                completion(err == nil ? "Alarm notification set for \(formatted)." : "Failed to set alarm: \(err!.localizedDescription)")
            }
        }
    }

    private func createEventKitReminder(text: String, dueIso: String?, completion: @escaping (String) -> Void) {
        eventStore.requestFullAccessToReminders { [weak self] granted, error in
            guard let self else { return }
            guard granted, error == nil else {
                completion("Reminders permission denied.")
                return
            }
            let reminder = EKReminder(eventStore: self.eventStore)
            reminder.title = text
            reminder.calendar = self.eventStore.defaultCalendarForNewReminders()
            if let iso = dueIso, let date = ISO8601DateFormatter().date(from: iso) {
                reminder.dueDateComponents = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute], from: date)
            }
            do {
                try self.eventStore.save(reminder, commit: true)
                completion("Reminder created: \"\(text)\"")
            } catch {
                completion("Failed to create reminder: \(error.localizedDescription)")
            }
        }
    }

    private func toggleTorch(_ turnOn: Bool) -> String {
        guard let device = AVCaptureDevice.default(for: .video), device.hasTorch else {
            return "This device does not have a flashlight."
        }
        do {
            try device.lockForConfiguration()
            device.torchMode = turnOn ? .on : .off
            device.unlockForConfiguration()
            return turnOn ? "Flashlight turned ON." : "Flashlight turned OFF."
        } catch {
            return "Failed to toggle flashlight: \(error.localizedDescription)"
        }
    }

    private func deviceInfoSummary() -> String {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let batt = UIDevice.current.batteryLevel
        let battStr = batt >= 0 ? "\(Int(batt * 100))%" : "Unknown"
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        return """
        Device Information:
        • Model: \(UIDevice.current.model) (\(UIDevice.current.name))
        • OS: iOS \(UIDevice.current.systemVersion)
        • Battery: \(battStr)
        • Total RAM: \(String(format: "%.1f", ramGB)) GB
        • Low Power Mode: \(ProcessInfo.processInfo.isLowPowerModeEnabled ? "Yes" : "No")
        """
    }
}
