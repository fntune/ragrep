import AppIntents
import AppKit
import ExtensionFoundation

@main
struct RagrepShortcutsExtension: AppIntentsExtension {}

struct SearchRagrepIntent: AppIntent {
    static var title: LocalizedStringResource { "Search Ragrep" }
    static var description: IntentDescription { IntentDescription("Search your connected knowledge in Ragrep.") }

    @Parameter(title: "Query") var query: String

    static var parameterSummary: some ParameterSummary { Summary("Search Ragrep for \(\.$query)") }

    @MainActor
    func perform() async throws -> some IntentResult {
        try await openRagrep(route: "search", query: query)
        return .result()
    }
}

struct AskRagrepIntent: AppIntent {
    static var title: LocalizedStringResource { "Ask Ragrep" }
    static var description: IntentDescription { IntentDescription("Open a question in Ragrep Ask. Submit it there to get an answer grounded in your knowledge.") }

    @Parameter(title: "Question") var question: String

    static var parameterSummary: some ParameterSummary { Summary("Ask Ragrep \(\.$question)") }

    @MainActor
    func perform() async throws -> some IntentResult {
        try await openRagrep(route: "ask", query: question)
        return .result()
    }
}

struct RagrepShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: SearchRagrepIntent(), phrases: ["Search in \(.applicationName)"], shortTitle: "Search", systemImageName: "magnifyingglass")
        AppShortcut(intent: AskRagrepIntent(), phrases: ["Ask \(.applicationName)"], shortTitle: "Ask", systemImageName: "sparkles")
    }
}

@MainActor
private func openRagrep(route: String, query: String) async throws {
    let app = Bundle.main.bundleURL
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
    var routeURL = URLComponents()
    routeURL.scheme = "ragrep"
    routeURL.host = route
    routeURL.queryItems = [URLQueryItem(name: "query", value: query)]
    guard Bundle(url: app)?.bundleIdentifier == "dev.ragrep.app", let url = routeURL.url else {
        throw CocoaError(.fileNoSuchFile)
    }
    _ = try await NSWorkspace.shared.open([url], withApplicationAt: app, configuration: .init())
}
