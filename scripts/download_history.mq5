//+------------------------------------------------------------------+
//|                                           download_history.mq5   |
//|                                    Force Download Historical Data |
//|                                                                    |
//| Usage:                                                             |
//|   1. Open MetaEditor in MT5                                       |
//|   2. Create new script, paste this code                           |
//|   3. Compile (F7)                                                  |
//|   4. Drag script onto any chart to run                            |
//|                                                                    |
//| This script opens charts for all symbols/timeframes to trigger    |
//| historical data download from the broker's server.                |
//+------------------------------------------------------------------+
#property copyright "Sovereign V5"
#property link      ""
#property version   "1.00"
#property script_show_inputs

//--- Input parameters
input int      WaitSecondsPerChart = 5;     // Seconds to wait per chart for download
input bool     CloseChartsAfter = true;      // Close opened charts when done
input string   SymbolSuffix = ".x";          // Symbol suffix for broker

//--- Symbol list (45 symbols)
string Symbols[] = {
   // 28 Forex pairs
   "AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD", "AUDUSD",
   "CADCHF", "CADJPY", "CHFJPY",
   "EURAUD", "EURCAD", "EURCHF", "EURGBP", "EURJPY", "EURNZD", "EURUSD",
   "GBPAUD", "GBPCAD", "GBPCHF", "GBPJPY", "GBPNZD", "GBPUSD",
   "NZDCAD", "NZDCHF", "NZDJPY", "NZDUSD",
   "USDCAD", "USDCHF", "USDJPY",
   // 2 Metals
   "XAUUSD", "XAGUSD",
   // 7 Indices
   "AUS200", "GER40", "JAP225", "NAS100", "SPX500", "UK100", "US30",
   // 6 Crypto
   "BTCUSD", "ETHUSD", "BNBUSD", "SOLUSD", "LTCUSD", "BCHUSD",
   // 2 Oil
   "BRENT", "WTI"
};

//--- Timeframe list (7 timeframes)
ENUM_TIMEFRAMES Timeframes[] = {
   PERIOD_M1,
   PERIOD_M5,
   PERIOD_M15,
   PERIOD_H1,
   PERIOD_H4,
   PERIOD_D1,
   PERIOD_W1
};

string TimeframeNames[] = {"M1", "M5", "M15", "H1", "H4", "D1", "W1"};

//--- Days of history to request per timeframe
int HistoryDays[] = {
   90,      // M1: 90 days
   730,     // M5: 2 years
   1095,    // M15: 3 years
   1095,    // H1: 3 years
   1825,    // H4: 5 years
   3650,    // D1: 10 years
   3650     // W1: 10 years
};

//+------------------------------------------------------------------+
//| Get full symbol name with suffix                                  |
//+------------------------------------------------------------------+
string GetFullSymbol(string baseSymbol)
{
   return baseSymbol + SymbolSuffix;
}

//+------------------------------------------------------------------+
//| Check if symbol exists in Market Watch                           |
//+------------------------------------------------------------------+
bool SymbolExists(string symbol)
{
   return SymbolInfoInteger(symbol, SYMBOL_EXIST);
}

//+------------------------------------------------------------------+
//| Add symbol to Market Watch if not present                        |
//+------------------------------------------------------------------+
bool AddToMarketWatch(string symbol)
{
   if(!SymbolSelect(symbol, true))
   {
      Print("Failed to add ", symbol, " to Market Watch");
      return false;
   }
   return true;
}

//+------------------------------------------------------------------+
//| Request historical data via CopyRates                            |
//+------------------------------------------------------------------+
int RequestHistoricalData(string symbol, ENUM_TIMEFRAMES tf, int days)
{
   datetime endTime = TimeCurrent();
   datetime startTime = endTime - days * 24 * 60 * 60;

   MqlRates rates[];
   ArraySetAsSeries(rates, true);

   // Request data - this triggers download from server
   int copied = CopyRates(symbol, tf, startTime, endTime, rates);

   return copied;
}

//+------------------------------------------------------------------+
//| Open chart to trigger data download                              |
//+------------------------------------------------------------------+
long OpenChartForDownload(string symbol, ENUM_TIMEFRAMES tf)
{
   long chartId = ChartOpen(symbol, tf);
   if(chartId == 0)
   {
      Print("Failed to open chart for ", symbol, " ", EnumToString(tf));
      return 0;
   }
   return chartId;
}

//+------------------------------------------------------------------+
//| Script program start function                                     |
//+------------------------------------------------------------------+
void OnStart()
{
   Print("=======================================================");
   Print("SOVEREIGN V5 - HISTORICAL DATA DOWNLOADER");
   Print("=======================================================");
   Print("Symbols: ", ArraySize(Symbols));
   Print("Timeframes: ", ArraySize(Timeframes));
   Print("Total combinations: ", ArraySize(Symbols) * ArraySize(Timeframes));
   Print("Wait per chart: ", WaitSecondsPerChart, " seconds");
   Print("=======================================================");

   int totalSymbols = ArraySize(Symbols);
   int totalTF = ArraySize(Timeframes);
   int successCount = 0;
   int failCount = 0;
   long openedCharts[];

   // Process each symbol
   for(int s = 0; s < totalSymbols; s++)
   {
      string fullSymbol = GetFullSymbol(Symbols[s]);

      // Check if symbol exists
      if(!SymbolExists(fullSymbol))
      {
         Print("[", s+1, "/", totalSymbols, "] Symbol not found: ", fullSymbol);
         failCount += totalTF;
         continue;
      }

      // Add to Market Watch
      if(!AddToMarketWatch(fullSymbol))
      {
         Print("[", s+1, "/", totalSymbols, "] Cannot add to Market Watch: ", fullSymbol);
         failCount += totalTF;
         continue;
      }

      Print("");
      Print("[", s+1, "/", totalSymbols, "] Processing ", fullSymbol, "...");

      // Process each timeframe
      for(int t = 0; t < totalTF; t++)
      {
         ENUM_TIMEFRAMES tf = Timeframes[t];
         string tfName = TimeframeNames[t];
         int histDays = HistoryDays[t];

         // Method 1: Request via CopyRates (triggers download)
         int barsReceived = RequestHistoricalData(fullSymbol, tf, histDays);

         if(barsReceived > 0)
         {
            Print("  ", tfName, ": ", barsReceived, " bars received");
            successCount++;
         }
         else
         {
            // Method 2: Try opening chart to force download
            Print("  ", tfName, ": CopyRates returned 0, trying ChartOpen...");
            long chartId = OpenChartForDownload(fullSymbol, tf);

            if(chartId > 0)
            {
               // Store chart ID for later closing
               int size = ArraySize(openedCharts);
               ArrayResize(openedCharts, size + 1);
               openedCharts[size] = chartId;

               // Wait for download
               Sleep(WaitSecondsPerChart * 1000);

               // Try again
               barsReceived = RequestHistoricalData(fullSymbol, tf, histDays);

               if(barsReceived > 0)
               {
                  Print("  ", tfName, ": ", barsReceived, " bars after chart open");
                  successCount++;
               }
               else
               {
                  Print("  ", tfName, ": Still no data");
                  failCount++;
               }
            }
            else
            {
               failCount++;
            }
         }

         // Small delay between requests
         Sleep(100);
      }
   }

   // Close opened charts if requested
   if(CloseChartsAfter)
   {
      Print("");
      Print("Closing ", ArraySize(openedCharts), " opened charts...");
      for(int i = 0; i < ArraySize(openedCharts); i++)
      {
         ChartClose(openedCharts[i]);
      }
   }

   // Final report
   Print("");
   Print("=======================================================");
   Print("DOWNLOAD COMPLETE");
   Print("=======================================================");
   Print("Successful: ", successCount);
   Print("Failed: ", failCount);
   Print("Total: ", successCount + failCount);
   Print("=======================================================");

   // Alert when done
   Alert("Historical data download complete! Success: ", successCount, ", Failed: ", failCount);
}
//+------------------------------------------------------------------+
