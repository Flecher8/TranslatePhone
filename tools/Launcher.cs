using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static void Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, ".venv", "Scripts", "pythonw.exe");
        try
        {
            if (!File.Exists(python))
                throw new FileNotFoundException("Не найдено окружение Python рядом с TranslatePhone.exe.");
            var options = new ProcessStartInfo(python, "-X utf8 -m translatephone");
            options.WorkingDirectory = root;
            options.UseShellExecute = false;
            options.CreateNoWindow = true;
            using (var child = Process.Start(options))
            {
                child.WaitForExit();
                if (child.ExitCode != 0)
                    throw new InvalidOperationException("Приложение завершилось с кодом " + child.ExitCode +
                        ". Для диагностики запустите в этой папке .venv\\Scripts\\python.exe -m translatephone.");
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "TranslatePhone", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
