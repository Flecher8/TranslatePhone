using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Automation;

internal static class PhoneLinkWindows
{
    private delegate bool WindowVisitor(IntPtr window, IntPtr context);
    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool EnumWindows(WindowVisitor visitor, IntPtr context);
    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll")]
    internal static extern bool IsIconic(IntPtr window);
    [DllImport("user32.dll")]
    internal static extern uint GetWindowThreadProcessId(IntPtr window, out int processId);
    [DllImport("kernel32.dll")]
    private static extern IntPtr OpenProcess(uint access, bool inherit, int processId);
    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int GetPackageFamilyName(IntPtr process, ref uint length, StringBuilder name);

    internal static List<IntPtr> VisibleWindows()
    {
        var allowed = new HashSet<int>();
        foreach (var process in Process.GetProcessesByName("PhoneExperienceHost"))
        {
            using (process)
            {
                var handle = OpenProcess(0x1000, false, process.Id); // PROCESS_QUERY_LIMITED_INFORMATION
                if (handle == IntPtr.Zero) continue;
                try
                {
                    var name = new StringBuilder(256);
                    uint length = (uint)name.Capacity;
                    if (GetPackageFamilyName(handle, ref length, name) == 0 &&
                        name.ToString() == "Microsoft.YourPhone_8wekyb3d8bbwe")
                        allowed.Add(process.Id);
                }
                finally { CloseHandle(handle); }
            }
        }
        var windows = new List<IntPtr>();
        if (allowed.Count == 0) return windows;
        if (!EnumWindows(delegate(IntPtr window, IntPtr unused) {
            int pid;
            GetWindowThreadProcessId(window, out pid);
            if (allowed.Contains(pid) && IsWindowVisible(window)) windows.Add(window);
            return true;
        }, IntPtr.Zero)) throw new Win32Exception(Marshal.GetLastWin32Error());
        return windows;
    }
}

internal sealed class CallControls
{
    private static readonly HashSet<string> Mute = Labels(
        "Mute", "Mute microphone", "Click to mute", "Отключить микрофон", "Нажмите, чтобы отключить звук",
        "Stumm schalten", "Stummschalten", "Zum Stummschalten klicken");
    private static readonly HashSet<string> Unmute = Labels(
        "Unmute", "Unmute microphone", "Click to unmute", "Включить микрофон", "Щелкните, чтобы включить звук",
        "Ton ein", "Stummschaltung aufheben", "Klicken Sie, um die Stummschaltung aufzuheben");
    private static readonly HashSet<string> End = Labels(
        "End call", "Hang up", "Завершить звонок", "Завершить вызов", "Gespräch beenden", "Auflegen", "Anruf beenden");
    private static readonly HashSet<string> EndIds = Labels("EndCallButton", "KeypadEndCallButton");
    private static readonly HashSet<string> MutedStatus = Labels("Muted", "Без звука", "Stumm geschaltet");
    private static readonly HashSet<string> PcStatus = Labels("Call on PC", "Звонок на компьютере", "Anruf auf dem PC");
    private static readonly Regex DurationStatus = new Regex(
        @"^(?:[0-9]{1,3}:)?[0-9]{1,3}:[0-9]{2} - (.+)$", RegexOptions.CultureInvariant);

    private static HashSet<string> Labels(params string[] values)
    {
        return new HashSet<string>(values, StringComparer.OrdinalIgnoreCase);
    }

    // Only strip known accelerator suffixes from Phone Link resource strings.
    private static string ActionLabel(string text)
    {
        text = (text ?? "").Trim();
        if (!text.EndsWith(")")) return text;
        int start = text.LastIndexOf('(');
        if (start < 1) return text;
        string shortcut = text.Substring(start).Replace(" ", "").ToUpperInvariant();
        if (shortcut == "(CTRL+SHIFT+M)" || shortcut == "(STRG+UMSCHALT+M)" ||
            shortcut == "(CTRL+SHIFT+H)" || shortcut == "(STRG+UMSCHALT+H)")
            return text.Substring(0, start).TrimEnd();
        return text;
    }

    private static bool? LabelState(string text)
    {
        string label = ActionLabel(text);
        if (Mute.Contains(label)) return false;
        if (Unmute.Contains(label)) return true;
        return null;
    }

    private readonly IntPtr window;
    private readonly int pid;
    private readonly AutomationElement root, mic, hangup, status;
    private readonly int[] rootId, micId, hangupId, statusId;

    private CallControls(IntPtr window, int pid, AutomationElement root,
                         AutomationElement mic, AutomationElement hangup, AutomationElement status = null)
    {
        this.window = window;
        this.pid = pid;
        this.root = root;
        this.mic = mic;
        this.hangup = hangup;
        this.status = status;
        rootId = root.GetRuntimeId();
        micId = mic.GetRuntimeId();
        hangupId = hangup.GetRuntimeId();
        statusId = status == null ? new int[0] : status.GetRuntimeId();
    }

    internal bool SameAs(CallControls other)
    {
        // Retain the original provider objects too. A newly-created window can reuse an HWND.
        return other != null && other.window == window && other.pid == pid &&
            rootId.SequenceEqual(other.rootId) && micId.SequenceEqual(other.micId) &&
            hangupId.SequenceEqual(other.hangupId) && statusId.SequenceEqual(other.statusId) &&
            root.Current.ProcessId == pid &&
            mic.Current.ProcessId == pid && hangup.Current.ProcessId == pid;
    }

    internal static CallControls Find(IEnumerable<IntPtr> windows)
    {
        var cache = new CacheRequest();
        cache.Add(AutomationElement.IsEnabledProperty);
        cache.Add(AutomationElement.IsOffscreenProperty);
        cache.Add(AutomationElement.ProcessIdProperty);
        cache.Add(AutomationElement.NameProperty);
        cache.Add(AutomationElement.HelpTextProperty);
        cache.Add(AutomationElement.AutomationIdProperty);
        var types = new OrCondition(
            new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.Button),
            new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.CheckBox));
        CallControls match = null, miniMatch = null;
        bool ambiguousMini = false;
        foreach (var window in windows)
        {
            int pid;
            PhoneLinkWindows.GetWindowThreadProcessId(window, out pid);
            var root = AutomationElement.FromHandle(window);
            if (pid == 0 || root.Current.ProcessId != pid) continue;
            bool minimized = PhoneLinkWindows.IsIconic(window);
            AutomationElementCollection controls;
            using (cache.Activate()) controls = root.FindAll(TreeScope.Descendants, types);
            var microphones = new List<AutomationElement>();
            var ends = new List<AutomationElement>();
            var miniMics = new List<AutomationElement>();
            var miniEnds = new List<AutomationElement>();
            var transfers = new List<AutomationElement>();
            foreach (AutomationElement control in controls)
            {
                var info = control.Cached;
                if (info.ProcessId != pid || (info.IsOffscreen && !minimized)) continue;
                if (info.AutomationId == "TransferButton") transfers.Add(control);
                if (!info.IsEnabled) continue;
                if (info.AutomationId == "MiniMuteButton") miniMics.Add(control);
                if (info.AutomationId == "MiniEndButton") miniEnds.Add(control);
                // The detached expanded/minimized views expose a model-bound accessible Name.
                bool unnamed = !info.IsOffscreen && String.IsNullOrEmpty(info.AutomationId);
                if (EndIds.Contains(info.AutomationId) || (unnamed &&
                    (End.Contains(ActionLabel(info.Name)) || End.Contains(ActionLabel(info.HelpText)))))
                    ends.Add(control);
                if (info.AutomationId == "MuteButton" || (unnamed &&
                    (LabelState(info.Name).HasValue || LabelState(info.HelpText).HasValue)))
                    microphones.Add(control);
            }
            if (miniMics.Count > 0 && miniEnds.Count > 0)
            {
                if (miniMics.Count != 1 || miniEnds.Count != 1 || transfers.Count != 1 || miniMatch != null)
                    ambiguousMini = true;
                else
                {
                    // Phone Link's MiniCallContactCard puts the model-bound duration/status
                    // TextBlock immediately before TransferButton. The separate window title
                    // and contact text must never be accepted as mute confirmation.
                    var status = TreeWalker.RawViewWalker.GetPreviousSibling(transfers[0]);
                    if (status != null && status.Current.ControlType == ControlType.Text &&
                        status.Current.ClassName == "TextBlock" && String.IsNullOrEmpty(status.Current.AutomationId) &&
                        status.Current.ProcessId == pid && (!status.Current.IsOffscreen || minimized))
                        miniMatch = new CallControls(window, pid, root, miniMics[0], miniEnds[0], status);
                }
            }
            if (ends.Count == 0 || microphones.Count == 0) continue;
            if (match != null || ends.Count != 1 || microphones.Count != 1 ||
                Automation.Compare(microphones[0], ends[0])) return null;
            match = new CallControls(window, pid, root, microphones[0], ends[0]);
        }
        return match ?? (ambiguousMini ? null : miniMatch);
    }

    internal bool? ReadMute()
    {
        if (!mic.Current.IsEnabled || !hangup.Current.IsEnabled) return null;
        if ((mic.Current.IsOffscreen || hangup.Current.IsOffscreen) &&
            !(PhoneLinkWindows.IsIconic(window) && (status != null ||
              (mic.Current.AutomationId == "MuteButton" && EndIds.Contains(hangup.Current.AutomationId))))) return null;
        var name = LabelState(mic.Current.Name);
        var hint = LabelState(mic.Current.HelpText);
        bool? reported = name ?? hint;
        if (status != null)
        {
            if (status.Current.ProcessId != pid || (status.Current.IsOffscreen && !PhoneLinkWindows.IsIconic(window)))
                return null;
            Match value = DurationStatus.Match(status.Current.Name ?? "");
            if (!value.Success) return null;
            string text = value.Groups[1].Value;
            if (PcStatus.Contains(text)) reported = false;
            else if (MutedStatus.Contains(text)) reported = true;
            else return null;
        }
        if (!reported.HasValue) return null;
        object pattern;
        if (mic.TryGetCurrentPattern(TogglePattern.Pattern, out pattern))
        {
            // WinUI updates IsChecked during OnClick, ahead of the asynchronous call mute.
            // Wait until Phone Link's separate action label matches it.
            var state = ((TogglePattern)pattern).Current.ToggleState;
            if (state == ToggleState.Indeterminate || (state == ToggleState.On) != reported.Value) return null;
            return reported;
        }
        if (status != null || !mic.TryGetCurrentPattern(InvokePattern.Pattern, out pattern)) return null;
        if (name.HasValue && hint.HasValue && name != hint) return null;
        // Without either the known model-bound control ID or a second action label,
        // an Invoke-only button with a static "Mute" name can't prove its initial state.
        if (mic.Current.AutomationId != "MuteButton" && !hint.HasValue) return null;
        return reported;
    }

    internal void Switch()
    {
        object pattern;
        if (mic.TryGetCurrentPattern(TogglePattern.Pattern, out pattern))
            ((TogglePattern)pattern).Toggle();
        else
            ((InvokePattern)mic.GetCurrentPattern(InvokePattern.Pattern)).Invoke();
    }
}

internal sealed class MuteSession
{
    private readonly Func<CallControls> find;
    private Mutex gate;
    private CallControls call;
    private bool originallyMuted, confirmed, releasedByUser, disconnected;
    private string lastRelease = "ok";

    internal MuteSession(Func<CallControls> find) { this.find = find; }

    private CallControls SameCall()
    {
        if (disconnected) return null;
        var current = find();
        if (current == null) return null;
        if (call.SameAs(current)) return current;
        disconnected = true;
        return null;
    }

    private bool WaitFor(bool expected)
    {
        var watch = Stopwatch.StartNew();
        do
        {
            var current = SameCall();
            if (disconnected) return false;
            if (current != null && current.ReadMute() == expected) return true;
            Thread.Sleep(40);
        } while (watch.ElapsedMilliseconds < 750);
        return false;
    }

    internal string Acquire()
    {
        if (call != null) return Check();
        lastRelease = "ok";
        if (gate == null)
        {
            // A second TranslatePhone window must not borrow the first one's temporary mute.
            var mutex = new Mutex(false, @"Local\TranslatePhone.PhoneLinkMute");
            bool acquired;
            try { acquired = mutex.WaitOne(0); }
            catch (AbandonedMutexException) { acquired = true; }
            if (!acquired) { mutex.Dispose(); return "failed"; }
            gate = mutex;
        }
        var target = find();
        bool? initial = target == null ? null : target.ReadMute();
        if (!initial.HasValue) { DropGate(); return "missing"; }
        call = target;
        originallyMuted = initial.Value;
        confirmed = originallyMuted;
        releasedByUser = disconnected = false;
        if (!originallyMuted)
        {
            // Pin before the action. A provider can apply it and still throw or time out.
            call.Switch();
            confirmed = WaitFor(true);
        }
        return confirmed ? "ok" : "failed";
    }

    internal string Check()
    {
        if (call == null || !confirmed || releasedByUser) return "lost";
        var current = SameCall();
        if (current == null) return "lost";
        bool? muted = current.ReadMute();
        if (muted == false) releasedByUser = true;
        return muted == true ? "ok" : "lost";
    }

    internal string Release()
    {
        if (call == null) { DropGate(); return lastRelease; }
        // If an attempted restore times out, never issue a second toggle on release/EOF.
        lastRelease = originallyMuted ? "lost" : "restore_failed";
        try
        {
            var current = SameCall();
            if (releasedByUser)
                return lastRelease = !originallyMuted && current != null && current.ReadMute() == false ? "ok" : "lost";
            if (current == null) return lastRelease;
            bool? muted = current.ReadMute();
            if (originallyMuted)
                return lastRelease = muted == true ? "kept_muted" : "lost";
            if (!confirmed && muted != true)
            {
                // The first request may be queued. Only restore a positively observed mute.
                if (!WaitFor(true)) return lastRelease;
                current = SameCall();
                if (current == null) return lastRelease;
                muted = current.ReadMute();
            }
            if (muted == false) return lastRelease = "ok";
            if (muted == true)
            {
                current.Switch();
                if (WaitFor(false)) lastRelease = "ok";
            }
            return lastRelease;
        }
        catch (Exception) { return lastRelease; }
        finally { call = null; DropGate(); }
    }

    private void DropGate()
    {
        if (gate == null) return;
        gate.ReleaseMutex();
        gate.Dispose();
        gate = null;
    }
}

internal static class PhoneLinkMute
{
    [MTAThread]
    private static int Main(string[] args)
    {
        Func<CallControls> find = () => CallControls.Find(PhoneLinkWindows.VisibleWindows());
        if (args.Length != 0)
        {
            if (args.Length != 1 || args[0] != "--probe") return 2;
            try
            {
                var call = find();
                bool? muted = call == null ? null : call.ReadMute();
                Console.WriteLine(!muted.HasValue ? "missing" : (muted.Value ? "muted" : "unmuted"));
            }
            catch (Exception) { Console.WriteLine("failed"); }
            return 0;
        }
        var session = new MuteSession(find);
        try
        {
            string command;
            while ((command = Console.ReadLine()) != null)
            {
                string result;
                try
                {
                    switch (command)
                    {
                        case "acquire": result = session.Acquire(); break;
                        case "check": result = session.Check(); break;
                        case "release": case "quit": result = session.Release(); break;
                        default: result = "failed"; break;
                    }
                }
                catch (Exception) { result = command == "check" ? "lost" : "failed"; }
                Console.WriteLine(result);
                if (command == "quit") break;
            }
        }
        catch (System.IO.IOException) { return 1; } // The parent closed its pipe.
        finally { session.Release(); }
        return 0;
    }
}
