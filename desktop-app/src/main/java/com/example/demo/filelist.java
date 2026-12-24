package com.example.demo;

import javafx.beans.property.BooleanProperty;

public class filelist {
    private String fileName;
    private String filePath;
    private String importDate;

    public filelist(String fileName, String filePath, String importDate) {
        this.fileName = fileName;
        this.filePath = filePath;
        this.importDate = importDate;
    }

    public String getFileName() {
        return fileName;
    }

    public String getFilePath() {
        return filePath;
    }

    public String getImportDate() {
        return importDate;
    }

    public void setFileName(String fileName) {
        this.fileName = fileName;
    }

    public void setFilePath(String filePath) {
        this.filePath = filePath;
    }

    public void setImportDate(String importDate) {
        this.importDate = importDate;
    }

    }
