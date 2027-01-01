use bevy::prelude::Message;

/// Actions shared by on-screen buttons and the headless control API.
///
/// Keeping these as messages means a headless command and a mouse click follow
/// exactly the same navigation and playback code path.
#[derive(Clone, Debug, Message)]
pub enum AppAction {
    ShowMainMenu,
    ShowTests,
    SelectTest(String),
    RunTest(String),
    StartTest,
    Activate(String),
    Pause,
    Resume,
    TogglePause,
    Restart,
    Back,
    Unavailable(String),
}
