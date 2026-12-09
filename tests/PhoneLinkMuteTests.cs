// Compile together with tools/PhoneLinkMute.cs using /main:PhoneLinkMuteTests and the
// .NET Framework WPF/UIAutomation assemblies. This fixture only supplies its own HWND.
using System;
using System.Threading;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Interop;
using System.Windows.Threading;

internal static class PhoneLinkMuteTests
{
    private static readonly ManualResetEvent Ready = new ManualResetEvent(false);
    private static Dispatcher ui;
    private static Window window;
    private static StackPanel panel;
    private static ButtonBase mic;
    private static IntPtr hwnd;
    private static bool backend;
    private static int switches;

    private static void StartFixture()
    {
        ui = Dispatcher.CurrentDispatcher;
        window = new Window {
            ShowActivated = false, ShowInTaskbar = false, WindowStyle = WindowStyle.None,
            Width = 280, Height = 180, Opacity = 0, Left = 10, Top = 10
        };
        panel = new StackPanel();
        window.Content = panel;
        window.Show();
        hwnd = new WindowInteropHelper(window).Handle;
        Ready.Set();
        Dispatcher.Run();
    }

    private static void Configure(bool initial = false, bool toggle = false, bool updateModel = true,
                                  string id = "MuteButton", bool addEnd = true, bool duplicate = false,
                                  bool mini = false, bool delayFirstMute = false)
    {
        ui.Invoke(new Action(delegate {
            switches = 0;
            backend = initial;
            panel.Children.Clear();
            string off = toggle ? "Stumm schalten" : "Отключить микрофон";
            string on = toggle ? "Ton ein" : "Включить микрофон";
            var status = new TextBlock { Text = "01:57 - " + (initial ? "Без звука" : "Звонок на компьютере") };
            Action update = delegate {
                backend = !backend;
                if (mini) status.Text = "01:58 - " + (backend ? "Без звука" : "Звонок на компьютере");
                else AutomationProperties.SetName(mic, backend ? on : off);
            };
            Action changed = delegate {
                switches++;
                if (!updateModel) return;
                if (delayFirstMute && switches == 1)
                {
                    var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(1000) };
                    timer.Tick += delegate { timer.Stop(); update(); };
                    timer.Start();
                }
                else update();
            };
            if (toggle)
            {
                var box = new ToggleButton { IsChecked = initial };
                box.Checked += delegate { changed(); };
                box.Unchecked += delegate { changed(); };
                mic = box;
            }
            else
            {
                var button = new Button();
                button.Click += delegate { changed(); };
                mic = button;
            }
            AutomationProperties.SetAutomationId(mic, mini ? "MiniMuteButton" : id);
            AutomationProperties.SetName(mic, initial && !mini ? on : off);
            panel.Children.Add(mic);
            if (addEnd)
            {
                var end = new Button { Content = "End call (Ctrl+Shift+H)" };
                AutomationProperties.SetAutomationId(end, mini ? "MiniEndButton" : "EndCallButton");
                panel.Children.Add(end);
            }
            if (duplicate)
            {
                var second = new Button { Content = "Mute" };
                AutomationProperties.SetAutomationId(second, "MuteButton");
                panel.Children.Add(second);
            }
            if (mini)
            {
                panel.Children.Add(new TextBlock { Text = "01:58 - Без звука" }); // decoy label
                panel.Children.Add(status);
                var transfer = new Button();
                AutomationProperties.SetAutomationId(transfer, "TransferButton");
                panel.Children.Add(transfer);
                panel.Children.Add(new TextBlock { Text = "Звонок на компьютере" }); // window title
            }
            window.UpdateLayout();
        }));
    }

    private static void Equal(object expected, object result, string name)
    {
        if (!Object.Equals(expected, result))
            throw new Exception(name + ": expected " + expected + ", got " + result);
    }

    [MTAThread]
    private static int Main()
    {
        var owner = new Thread(StartFixture) { IsBackground = true };
        owner.SetApartmentState(ApartmentState.STA);
        owner.Start();
        if (!Ready.WaitOne(5000)) throw new Exception("fixture window did not start");
        Func<CallControls> find = () => CallControls.Find(new[] { hwnd });
        try
        {
            foreach (bool toggle in new[] { true, false })
            {
                Configure(toggle: toggle);
                var session = new MuteSession(find);
                Equal("ok", session.Acquire(), "confirmed mute");
                Equal(true, backend, "model muted");
                Equal("ok", session.Check(), "guard");
                Equal("ok", session.Acquire(), "duplicate acquire");
                Equal("ok", session.Release(), "verified restore");
                Equal("ok", session.Release(), "duplicate release");
                Equal(false, backend, "model unmuted");
                Equal(2, switches, "only two actions");
            }
            Configure(initial: true);
            var preMuted = new MuteSession(find);
            Equal("ok", preMuted.Acquire(), "pre-muted");
            Equal("kept_muted", preMuted.Release(), "pre-muted retained");
            Equal(0, switches, "no action for pre-muted");

            Configure(toggle: true, updateModel: false);
            var visual = new MuteSession(find);
            Equal("failed", visual.Acquire(), "visual change alone");
            Equal("restore_failed", visual.Release(), "uncertain provider");
            Equal(1, switches, "no blind rollback");
            Configure(addEnd: false);
            Equal("missing", new MuteSession(find).Acquire(), "no in-call anchor");
            Configure(duplicate: true);
            Equal("missing", new MuteSession(find).Acquire(), "ambiguous mute");
            Configure(id: "NotificationsMute");
            Equal("missing", new MuteSession(find).Acquire(), "different control");
            Configure(id: "MiniMuteButton");
            Equal("missing", new MuteSession(find).Acquire(), "static embedded button");
            Configure(mini: true, toggle: true);
            var compact = new MuteSession(find);
            Equal("ok", compact.Acquire(), "embedded model status");
            Equal(true, backend, "embedded muted");
            Equal("ok", compact.Check(), "embedded guard");
            Equal("ok", compact.Release(), "embedded restored");
            Equal(false, backend, "embedded unmuted");
            Configure(mini: true, toggle: true, updateModel: false);
            var decoy = new MuteSession(find);
            Equal("failed", decoy.Acquire(), "embedded ignores unrelated status-like text");
            Equal("restore_failed", decoy.Release(), "uncertain embedded provider");
            Equal(1, switches, "no action using decoy label");
            Configure(toggle: true, delayFirstMute: true);
            var late = new MuteSession(find);
            Equal("failed", late.Acquire(), "provider reported too late");
            Equal("ok", late.Release(), "late confirmation still restored");
            Equal(false, backend, "late mute left unmuted");
            Equal(2, switches, "one late mute and one restore");

            Configure();
            var detached = new MuteSession(find);
            Equal("ok", detached.Acquire(), "matched original");
            Configure(initial: true);  // new mic + end in same HWND
            Equal("lost", detached.Check(), "replaced call");
            Equal("restore_failed", detached.Release(), "no action on replacement");
            Equal(0, switches, "new call left alone");

            Configure(toggle: true);
            var manual = new MuteSession(find);
            Equal("ok", manual.Acquire(), "manual override setup");
            string concurrent = null;
            var contender = new Thread(new ThreadStart(delegate {
                var other = new MuteSession(find);
                try { concurrent = other.Acquire(); }
                finally { other.Release(); }
            }));
            contender.Start();
            contender.Join();
            Equal("failed", concurrent, "parallel helper can't borrow temporary mute");
            ui.Invoke(new Action(() => ((ToggleButton)mic).IsChecked = false));
            Equal("lost", manual.Check(), "external unmute");
            Equal("ok", manual.Release(), "external unmute retained");
            Equal(2, switches, "no action after external unmute");
            Console.WriteLine("Native Phone Link mute fixture passed.");
            return 0;
        }
        finally
        {
            ui.Invoke(new Action(() => { window.Close(); ui.BeginInvokeShutdown(DispatcherPriority.Send); }));
            owner.Join(2000);
        }
    }
}
