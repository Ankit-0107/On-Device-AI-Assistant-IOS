import Foundation

/// Deterministic fast-path command parser mirroring Android `AssistantCommandParser.kt`.
/// Evaluates `openSettings` before `openApp` and guards multi-step/PDF phrases so complex
/// requests fall through to the GBNF-constrained LLM agent.
final class AssistantCommandParser {

    func parse(_ message: String) -> AssistantAction? {
        let original = message.trimmingCharacters(in: .whitespacesAndNewlines)
        let command = original.lowercased()
        guard !command.isEmpty else { return nil }

        return parseOpenSettings(command)
            ?? parseSetAlarm(command)
            ?? parseSetTimer(command)
            ?? parseCreateNote(command, original: original)
            ?? parseDeleteNote(command)
            ?? parseGetNotes(command)
            ?? parseCreateReminder(command, original: original)
            ?? parseMakeCall(command)
            ?? parseSendMessage(command, original: original)
            ?? parsePlayMusic(command)
            ?? parseGetDeviceInfo(command)
            ?? parseSearchWeb(command)
            ?? parseFlashlight(command)
            ?? parseTakePhoto(command)
            ?? parseBrightness(command)
            ?? parseWifi(command)
            ?? parseBluetooth(command)
            ?? parseOpenApp(command)
    }

    private func match(_ pattern: String, in text: String) -> [String]? {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let result = regex.firstMatch(in: text, options: [], range: range) else { return nil }
        return (0..<result.numberOfRanges).map { idx in
            let r = result.range(at: idx)
            guard r.location != NSNotFound, let sr = Range(r, in: text) else { return "" }
            return String(text[sr])
        }
    }

    private func matchesWhole(_ pattern: String, in text: String) -> Bool {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else { return false }
        let range = NSRange(text.startIndex..., in: text)
        return regex.firstMatch(in: text, options: [], range: range) != nil
    }

    private func convertTo24Hour(_ hour: Int, period: String) -> Int {
        if period == "am" && hour == 12 { return 0 }
        if period == "am" { return hour }
        if period == "pm" && hour == 12 { return 12 }
        if period == "pm" { return hour + 12 }
        return hour
    }

    private func parseOpenSettings(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:open|go\s+to|show)\s+(?:the\s+)?settings(?:\s+(.+))?$"#, in: command) else { return nil }
        let section = g[1].trimmingCharacters(in: .whitespaces)
        return .openSettings(section: section.isEmpty ? nil : section)
    }

    private func parseOpenApp(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:open|launch|start|run)\s+(.+?)\s*$"#, in: command) else { return nil }
        var appName = g[1].trimmingCharacters(in: .whitespaces)
        if appName.hasPrefix("the ") { appName = String(appName.dropFirst(4)) }
        if appName.hasSuffix(" app") { appName = String(appName.dropLast(4)) }
        appName = appName.trimmingCharacters(in: .whitespaces)
        guard !appName.isEmpty else { return nil }

        let blocked = [" and ", " then ", ".pdf", " pdf", " document", "my notes", "my file", "settings"]
        if blocked.contains(where: { appName.contains($0) }) { return nil }
        return .openApp(query: appName)
    }

    private func parseSetAlarm(_ command: String) -> AssistantAction? {
        if let g = match(#"(?:set\s+(?:an?\s+)?alarm|alarm|wake\s+me\s+up)(?:\s+(?:for|at|to))?\s+(\d{1,2})[:\s](\d{2})(?:\s*(am|pm))?"#, in: command),
           let rawH = Int(g[1]), let m = Int(g[2]) {
            let h = convertTo24Hour(rawH, period: g[3])
            if (0...23).contains(h) && (0...59).contains(m) {
                return .setAlarm(hour: h, minute: m, label: nil)
            }
        }
        if let g = match(#"(?:set\s+(?:an?\s+)?alarm|alarm|wake\s+me\s+up)(?:\s+(?:for|at|to))?\s+(\d{1,2})\s*(am|pm)"#, in: command),
           let rawH = Int(g[1]) {
            let h = convertTo24Hour(rawH, period: g[2])
            if (0...23).contains(h) {
                return .setAlarm(hour: h, minute: 0, label: nil)
            }
        }
        return nil
    }

    private func parseSetTimer(_ command: String) -> AssistantAction? {
        guard let g = match(#"(?:set\s+(?:a\s+)?timer|timer|countdown)(?:\s+(?:for|of))?\s+(?:(\d+)\s*(?:hours?|hrs?|h)\s*)?(?:(\d+)\s*(?:minutes?|mins?|m)\s*)?(?:(\d+)\s*(?:seconds?|secs?|s))?"#, in: command) else {
            return nil
        }
        let h = Int(g[1]) ?? 0
        let m = Int(g[2]) ?? 0
        let s = Int(g[3]) ?? 0
        let total = h * 3600 + m * 60 + s
        return total > 0 ? .setTimer(seconds: total, label: nil) : nil
    }

    private func parseCreateNote(_ command: String, original: String) -> AssistantAction? {
        guard let g = match(#"^(?:make\s+a\s+note|take\s+a\s+note|save\s+(?:a\s+)?note|note\s+down|write\s+(?:a\s+)?note|jot\s+down|memo|save\s+(?:a\s+)?memo|new\s+note)[\s:]*(.+)$"#, in: command) else {
            return nil
        }
        let noteLower = g[1].trimmingCharacters(in: .whitespaces)
        guard !noteLower.isEmpty else { return nil }
        let suffix = original.suffix(noteLower.count)
        return .createNote(text: String(suffix).trimmingCharacters(in: .whitespaces))
    }

    private func parseDeleteNote(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:delete|remove|erase)\s+note\s+(?:#?\s*)?(\d+)$"#, in: command),
              let idx = Int(g[1]), idx >= 1 else { return nil }
        return .deleteNote(index: idx - 1)
    }

    private func parseGetNotes(_ command: String) -> AssistantAction? {
        matchesWhole(#"^(?:show|list|get|display|view|read)\s+(?:my\s+|all\s+)?(?:notes|memos|note|memo)$"#, in: command) ? .getNotes : nil
    }

    private func parseCreateReminder(_ command: String, original: String) -> AssistantAction? {
        guard let g = match(#"^(?:remind\s+me\s+(?:to\s+)?|set\s+(?:a\s+)?reminder\s+(?:to\s+|for\s+)?|reminder[\s:]*)(.+)$"#, in: command) else {
            return nil
        }
        let body = g[1].trimmingCharacters(in: .whitespaces)
        guard !body.isEmpty else { return nil }
        let suffix = original.suffix(body.count)
        return .createReminder(text: String(suffix).trimmingCharacters(in: .whitespaces), dueIso: nil)
    }

    private func parseMakeCall(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:call|phone|dial|ring|make\s+(?:a\s+)?call\s+(?:to\s+)?)\s*([\d\s\-+()]+)$"#, in: command) else {
            return nil
        }
        let num = g[1].replacingOccurrences(of: #"[\s\-()]"#, with: "", options: .regularExpression)
        return num.count >= 3 ? .makeCall(phoneNumber: num) : nil
    }

    private func parseSendMessage(_ command: String, original: String) -> AssistantAction? {
        guard let g = match(#"^(?:send\s+(?:a\s+)?(?:message|text|sms)|text|sms)\s+(?:to\s+)?([\d\s\-+()]+?)\s+(?:saying|that|message|:)?\s*(.+)$"#, in: command) else {
            return nil
        }
        let num = g[1].replacingOccurrences(of: #"[\s\-()]"#, with: "", options: .regularExpression)
        let body = g[2].trimmingCharacters(in: .whitespaces)
        guard num.count >= 3, !body.isEmpty else { return nil }
        let suffix = original.suffix(body.count)
        return .sendMessage(phoneNumber: num, message: String(suffix).trimmingCharacters(in: .whitespaces))
    }

    private func parsePlayMusic(_ command: String) -> AssistantAction? {
        matchesWhole(#"^(?:play\s+(?:some\s+)?music|open\s+music(?:\s+player)?|start\s+music|music\s+player)$"#, in: command) ? .playMusic : nil
    }

    private func parseGetDeviceInfo(_ command: String) -> AssistantAction? {
        matchesWhole(#"^(?:device\s+info|system\s+info|phone\s+info|battery\s+(?:status|level|info)|about\s+(?:this\s+)?phone|show\s+device\s+info|what(?:'s|\s+is)\s+my\s+(?:phone|device|battery))$"#, in: command) ? .getDeviceInfo : nil
    }

    private func parseSearchWeb(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:search\s+(?:for\s+|the\s+web\s+for\s+)?|google\s+|look\s+up\s+|find\s+(?:out\s+)?)(.+)$"#, in: command) else {
            return nil
        }
        let q = g[1].trimmingCharacters(in: .whitespaces)
        return q.isEmpty ? nil : .searchWeb(query: q)
    }

    private func parseFlashlight(_ command: String) -> AssistantAction? {
        if matchesWhole(#"^(?:turn\s+on\s+(?:the\s+)?(?:flashlight|torch)|(?:flashlight|torch)\s+on|enable\s+(?:the\s+)?(?:flashlight|torch))$"#, in: command) {
            return .toggleFlashlight(turnOn: true)
        }
        if matchesWhole(#"^(?:turn\s+off\s+(?:the\s+)?(?:flashlight|torch)|(?:flashlight|torch)\s+off|disable\s+(?:the\s+)?(?:flashlight|torch))$"#, in: command) {
            return .toggleFlashlight(turnOn: false)
        }
        return nil
    }

    private func parseTakePhoto(_ command: String) -> AssistantAction? {
        matchesWhole(#"^(?:take\s+(?:a\s+)?(?:photo|picture|selfie|pic)|capture\s+(?:a\s+)?(?:photo|picture|image))$"#, in: command) ? .takePhoto : nil
    }

    private func parseBrightness(_ command: String) -> AssistantAction? {
        guard let g = match(#"^(?:set\s+)?brightness\s+(?:to\s+)?(\d{1,3})\s*%?$"#, in: command),
              let lvl = Int(g[1]), (0...100).contains(lvl) else { return nil }
        return .setBrightness(level: lvl)
    }

    private func parseWifi(_ command: String) -> AssistantAction? {
        if matchesWhole(#"^(?:turn\s+on\s+(?:the\s+)?wi-?fi|wi-?fi\s+on|enable\s+(?:the\s+)?wi-?fi|connect\s+(?:to\s+)?wi-?fi)$"#, in: command) {
            return .toggleWifi(enable: true)
        }
        if matchesWhole(#"^(?:turn\s+off\s+(?:the\s+)?wi-?fi|wi-?fi\s+off|disable\s+(?:the\s+)?wi-?fi|disconnect\s+wi-?fi)$"#, in: command) {
            return .toggleWifi(enable: false)
        }
        return nil
    }

    private func parseBluetooth(_ command: String) -> AssistantAction? {
        if matchesWhole(#"^(?:turn\s+on\s+(?:the\s+)?bluetooth|bluetooth\s+on|enable\s+(?:the\s+)?bluetooth)$"#, in: command) {
            return .toggleBluetooth(enable: true)
        }
        if matchesWhole(#"^(?:turn\s+off\s+(?:the\s+)?bluetooth|bluetooth\s+off|disable\s+(?:the\s+)?bluetooth)$"#, in: command) {
            return .toggleBluetooth(enable: false)
        }
        return nil
    }
}
