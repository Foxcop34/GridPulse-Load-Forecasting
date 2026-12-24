package com.example.demo;

import java.io.*;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.List;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

public class CSVWriteAndRead {

    static String filedataPath = "src/main/resources/filedata.csv";
    static String tempFilePath = "src/main/resources/filedata_temp.csv";

    //fileAdder最好能改/加的功能：2检测新导入的文件是否已存在，如已存在则仅更新importData并挪到第二行
    public void fileAdder(String fileName, String filePath, String importDate) {
        String newRowData = fileName + "," + filePath + "," + importDate + "\n";

        // 创建临时文件来保存修改后的内容
        Path tempFilePath = Paths.get(CSVWriteAndRead.tempFilePath);

        try {
            // 读取原始CSV文件内容到内存中
            BufferedReader reader = new BufferedReader(new FileReader(filedataPath));
            StringBuilder csvContent = new StringBuilder();
            // 逐行读取并保存内容
            String line;
            while ((line = reader.readLine()) != null) {
                csvContent.append(line).append("\n");
            }

            // 关闭原始CSV文件读取器
            reader.close();

            // 在第二行位置插入新行数据
            csvContent.insert(csvContent.indexOf("\n") + 1, newRowData);

            // 把修改后的内容写回到临时文件
            BufferedWriter writer = new BufferedWriter(new FileWriter(tempFilePath.toFile()));
            writer.write(csvContent.toString());

            // 关闭临时文件写入器
            writer.close();

            // 替换原始CSV文件
            Files.move(tempFilePath, Paths.get(filedataPath), StandardCopyOption.REPLACE_EXISTING);

            System.out.println("CSV文件插入行成功！");

        } catch (IOException e) {
            e.printStackTrace();
        }
    }


    public static String getFilePath(int rowIndex) {
        CSVParser csvParser;

        try {
            csvParser = new CSVParser(new FileReader(filedataPath), CSVFormat.DEFAULT.withHeader());
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
        List<CSVRecord> records = csvParser.getRecords();
        String path = records.get(rowIndex).get("filePath");
        try {
            csvParser.close();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
        return path;
    }

    public static void fileDeleter(int rowToDelete) {
        Path tempFilePath = Paths.get(CSVWriteAndRead.tempFilePath);

        try {
            // 读取原始CSV文件内容到内存中
            BufferedReader reader = new BufferedReader(new FileReader(filedataPath));
            StringBuilder csvContent = new StringBuilder();

            // 记录当前行号
            int lineNumber = -1;

            // 逐行读取并保存内容
            String line;
            while ((line = reader.readLine()) != null) {
                if(lineNumber != rowToDelete)
                    csvContent.append(line).append("\n");
                lineNumber++;
            }

            // 关闭原始CSV文件读取器
            reader.close();

            // 把修改后的内容写回到临时文件
            BufferedWriter writer = new BufferedWriter(new FileWriter(tempFilePath.toFile()));
            writer.write(csvContent.toString());

            // 关闭临时文件写入器
            writer.close();

            // 替换原始CSV文件
            Files.move(tempFilePath, Paths.get(filedataPath), StandardCopyOption.REPLACE_EXISTING);

            System.out.println("deleted" + lineNumber);

        } catch (IOException e) {
            e.printStackTrace();
        }
    }
public static void TXTWriter(String text){
        try {
        // 创建一个BufferedWriter对象，用于写入文件
        BufferedWriter writer = new BufferedWriter(new FileWriter("UsedPreviousDataFilePath.txt"));
        // 写入文本内容
        writer.write(text);
        // 关闭写入器
        writer.close();
    } catch (IOException e) {
        e.printStackTrace();
    }
}

}
