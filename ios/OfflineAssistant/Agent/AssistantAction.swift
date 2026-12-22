import Foundation

/// Mirrors Android `AssistantAction.kt` and `contracts/tool_schemas.json` (all 20 typed tools).
enum AssistantAction: Equatable {
    case openApp(query: String)
    case createNote(text: String)
    case getNotes
    case deleteNote(index: Int) // 0-based internally (parsed from 1-based user input)
    case setAlarm(hour: Int, minute: Int, label: String?)
    case setTimer(seconds: Int, label: String?)
    case createReminder(text: String, dueIso: String?)
    case makeCall(phoneNumber: String)
    case sendMessage(phoneNumber: String, message: String)
    case playMusic
    case getDeviceInfo
    case searchWeb(query: String)
    case toggleFlashlight(turnOn: Bool)
    case takePhoto
    case openSettings(section: String?)
    case setBrightness(level: Int)
    case toggleWifi(enable: Bool)
    case toggleBluetooth(enable: Bool)
    case searchDocuments(query: String, topK: Int)
    case searchNotes(query: String, topK: Int)
}
