import Foundation

/// JSON-backed note storage inside the app's Documents directory.
/// Avoids the newline-delimiter bug from the early Android SharedPreferences store.
final class NoteStorage {
    private let fileURL: URL

    init(filename: String = "offline_assistant_notes.json") {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        self.fileURL = docs.appendingPathComponent(filename)
    }

    func getNotes() -> [String] {
        guard let data = try? Data(contentsOf: fileURL),
              let notes = try? JSONDecoder().decode([String].self, from: data) else {
            return []
        }
        return notes
    }

    func saveNote(_ text: String) {
        var notes = getNotes()
        notes.append(text)
        persist(notes)
    }

    func deleteNote(at index: Int) -> String? {
        var notes = getNotes()
        guard notes.indices.contains(index) else { return nil }
        let removed = notes.remove(at: index)
        persist(notes)
        return removed
    }

    func clearAll() {
        persist([])
    }

    private func persist(_ notes: [String]) {
        guard let data = try? JSONEncoder().encode(notes) else { return }
        try? data.write(to: fileURL, options: .atomic)
    }
}
