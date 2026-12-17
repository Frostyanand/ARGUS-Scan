using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Threading;

namespace ArgusScanLauncher
{
    internal static class Program
    {
        private const int JobObjectExtendedLimitInformation = 9;
        private const uint JobObjectLimitKillOnJobClose = 0x2000;

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(
            IntPtr hJob,
            int infoType,
            ref JOBOBJECT_EXTENDED_LIMIT_INFORMATION lpJobObjectInfo,
            uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        private static IntPtr CreateKillOnCloseJob()
        {
            IntPtr job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) return IntPtr.Zero;

            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = JobObjectLimitKillOnJobClose;
            uint len = (uint)Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, ref info, len))
            {
                CloseHandle(job);
                return IntPtr.Zero;
            }
            return job;
        }

        private static int FindFreePort(int startPort, int endPort)
        {
            for (int port = startPort; port <= endPort; port++)
            {
                TcpListener listener = null;
                try
                {
                    listener = new TcpListener(IPAddress.Loopback, port);
                    listener.Start();
                    return port;
                }
                catch (SocketException)
                {
                    // Port in use
                }
                finally
                {
                    if (listener != null) listener.Stop();
                }
            }
            return startPort;
        }

        private static bool WaitForHealth(string url, int timeoutSeconds)
        {
            DateTime deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);
            while (DateTime.UtcNow < deadline)
            {
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(url);
                    req.Timeout = 1000;
                    req.Method = "GET";
                    using (var resp = (HttpWebResponse)req.GetResponse())
                    {
                        if (resp.StatusCode == HttpStatusCode.OK)
                        {
                            return true;
                        }
                    }
                }
                catch
                {
                    // Server still starting
                }
                Thread.Sleep(400);
            }
            return false;
        }

        private static int Main()
        {
            Console.Title = "ARGUS-Scan Local Workstation";
            string repoRoot = Path.GetFullPath(AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\'));

            string venvPrimary = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
            string venvGpu = Path.Combine(repoRoot, "dr", ".venv_gpu", "Scripts", "python.exe");
            string pythonExe = File.Exists(venvPrimary) ? venvPrimary : (File.Exists(venvGpu) ? venvGpu : null);

            if (pythonExe == null)
            {
                Console.WriteLine("[ARGUS-Scan] Python environment not found.");
                Console.WriteLine("Run setup.bat first to install dependencies and prepare the workstation.");
                Console.WriteLine("Press any key to exit...");
                Console.ReadKey(true);
                return 1;
            }

            string iqaCheckpoint = Path.Combine(repoRoot, "dr", "outputs", "models", "iqa_ema.pt");
            if (!File.Exists(iqaCheckpoint))
            {
                Console.WriteLine("[ARGUS-Scan] Warning: Model checkpoints were not found in dr\\outputs\\models.");
                Console.WriteLine("The web interface will launch, but run setup.bat to download model weights before scanning.");
                Console.WriteLine();
            }

            int port = FindFreePort(8000, 8025);
            string baseUrl = string.Format("http://127.0.0.1:{0}", port);
            string healthUrl = baseUrl + "/api/health";

            Console.WriteLine("============================================================");
            Console.WriteLine("  ARGUS-Scan Local Clinical Screening Server");
            Console.WriteLine("============================================================");
            Console.WriteLine("  Python : " + pythonExe);
            Console.WriteLine("  URL    : " + baseUrl);
            Console.WriteLine("  Press Q or close this window to stop the server.");
            Console.WriteLine("============================================================");

            IntPtr jobHandle = CreateKillOnCloseJob();
            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = string.Format("-m uvicorn dr.infer.ui_server:app --host 127.0.0.1 --port {0}", port),
                WorkingDirectory = repoRoot,
                UseShellExecute = false,
                CreateNoWindow = false
            };

            string drSrc = Path.Combine(repoRoot, "dr", "src");
            string existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? "";
            psi.EnvironmentVariables["PYTHONPATH"] = string.IsNullOrEmpty(existingPyPath)
                ? drSrc
                : drSrc + ";" + existingPyPath;
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";

            Process serverProc = Process.Start(psi);
            if (serverProc == null)
            {
                Console.WriteLine("[ARGUS-Scan] Failed to start backend server process.");
                return 1;
            }

            if (jobHandle != IntPtr.Zero)
            {
                AssignProcessToJobObject(jobHandle, serverProc.Handle);
            }

            Console.CancelKeyPress += (sender, e) =>
            {
                e.Cancel = true;
                try { if (!serverProc.HasExited) serverProc.Kill(); } catch { }
            };

            if (WaitForHealth(healthUrl, 30))
            {
                try
                {
                    Process.Start(new ProcessStartInfo(baseUrl) { UseShellExecute = true });
                }
                catch (Exception ex)
                {
                    Console.WriteLine("[ARGUS-Scan] Open this URL in your browser: " + baseUrl + " (" + ex.Message + ")");
                }
            }
            else
            {
                Console.WriteLine("[ARGUS-Scan] Server took longer than expected to respond. Check logs above.");
            }

            while (!serverProc.HasExited)
            {
                if (Console.KeyAvailable)
                {
                    var key = Console.ReadKey(true);
                    if (key.Key == ConsoleKey.Q)
                    {
                        Console.WriteLine("[ARGUS-Scan] Stopping local server...");
                        try { serverProc.Kill(); } catch { }
                        break;
                    }
                }
                Thread.Sleep(250);
            }

            if (jobHandle != IntPtr.Zero)
            {
                CloseHandle(jobHandle);
            }

            return 0;
        }
    }
}
