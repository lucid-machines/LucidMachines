using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text.Json;
using System.Windows;

namespace PolysomStudio.Windows;

public partial class MainWindow
{
    private const string Repository = "lucid-machines/LucidMachines";
    private const string SetupName = "PolysomStudioSetup.exe";
    private Version? _newVersion;
    private byte[]? _expectedHash;

    private async Task CheckForUpdatesAsync()
    {
        if (_workspaceRoot is null || Environment.GetEnvironmentVariable("LUCID_NO_UPDATE_CHECK") != null ||
            Path.Exists(Path.Combine(_workspaceRoot, ".git")) ||
            !Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory).Equals(
                Path.Combine(_workspaceRoot, "app"), StringComparison.OrdinalIgnoreCase)) return;
        try
        {
            using var client = new HttpClient { Timeout = TimeSpan.FromSeconds(8) };
            client.DefaultRequestHeaders.UserAgent.ParseAdd("PolysomStudio");
            using var json = JsonDocument.Parse(await client.GetStringAsync(
                $"https://api.github.com/repos/{Repository}/releases/latest"));
            var release = json.RootElement;
            var tag = release.GetProperty("tag_name").GetString();
            if (release.GetProperty("draft").GetBoolean() || release.GetProperty("prerelease").GetBoolean() ||
                tag == null || !tag.StartsWith('v') || !Version.TryParse(tag[1..], out var next) ||
                next.Build < 0 || next.Revision >= 0 || tag != $"v{next}" ||
                next <= typeof(MainWindow).Assembly.GetName().Version!) return;
            var asset = release.GetProperty("assets").EnumerateArray().First(a =>
                a.GetProperty("name").GetString() == SetupName);
            var digest = asset.GetProperty("digest").GetString();
            if (digest?.Length != 71 || !digest.StartsWith("sha256:") || _closing) return;
            _expectedHash = Convert.FromHexString(digest[7..]);
            _newVersion = next;
            UpdateMessage.Text = $"Polysom Studio {next} is available. Save your work before updating.";
            UpdateBar.Visibility = Visibility.Visible;
        }
        catch (Exception ex) { Debug.WriteLine($"Update check skipped: {ex.Message}"); }
    }

    private void DismissUpdate(object sender, RoutedEventArgs e) => UpdateBar.Visibility = Visibility.Collapsed;

    private async Task RequireIdleAsync()
    {
        foreach (var (path, field) in new[] { ("training", "is_training"), ("finetune", "is_running") })
        {
            using var status = JsonDocument.Parse(await _http.GetStringAsync($"http://127.0.0.1:{_port}/v1/{path}/status"));
            if (status.RootElement.GetProperty(field).GetBoolean())
                throw new InvalidOperationException("Finish training or fine-tuning before updating.");
        }
    }

    private async void InstallUpdate_Click(object sender, RoutedEventArgs e)
    {
        if (_expectedHash is null || _newVersion is null || _workspaceRoot is null || _closing) return;
        InstallUpdate.IsEnabled = false;
        UpdateBar.IsEnabled = false;
        try
        {
            await RequireIdleAsync();
            UpdateMessage.Text = $"Downloading and verifying Polysom Studio {_newVersion}…";
            var file = Path.Combine(Directory.CreateTempSubdirectory("Polysom-").FullName, SetupName);
            using var client = new HttpClient();
            using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(20));
            using var source = await client.GetStreamAsync(
                $"https://github.com/{Repository}/releases/download/v{_newVersion}/{SetupName}", timeout.Token);
            await using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true))
                await source.CopyToAsync(output, timeout.Token);
            await using var verified = File.OpenRead(file);
            if (!CryptographicOperations.FixedTimeEquals(await SHA256.HashDataAsync(verified, timeout.Token), _expectedHash))
                throw new InvalidDataException("Installer checksum mismatch. Nothing was installed.");
            if (_closing) return;
            await RequireIdleAsync();
            if (_closing) return;
            var setup = new ProcessStartInfo(file) { UseShellExecute = false };
            foreach (var arg in new[] { "/SILENT", "/NORESTART", "/UPDATE=1", "/DIR=" + _workspaceRoot })
                setup.ArgumentList.Add(arg);
            using var process = Process.Start(setup) ?? throw new InvalidOperationException("Setup could not start.");
            Close();
        }
        catch (Exception ex)
        {
            UpdateMessage.Text = $"Update stopped: {ex.Message}";
            InstallUpdate.IsEnabled = UpdateBar.IsEnabled = true;
        }
    }
}
